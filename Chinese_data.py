"""Prepare hourly charging station data and enrich it with weather."""

import argparse
from pathlib import Path

import pandas as pd

from weather_price_data import load_and_clean_weather_data


DEFAULT_DATA_DIR = (
    Path(__file__).resolve().parent / "data_sets" / "EV_data" / "chinese_public_data"
)
MAX_MISSING_PCT = 5.7
MAX_ZERO_PCT = 5
STEPS_PER_DAY = 288
HISTORY_DAYS = 14
IMPUTE_COLUMNS = ("volume", "s_price", "e_price", "busy")
REQUIRED_VALUE_COLUMNS = ["volume", "s_price", "e_price"]


def select_stations(raw_files: list[Path], selected_dir: Path) -> list[Path]:
    """Apply the notebook's rounded missing-volume and zero-volume thresholds."""
    retained = []
    for path in raw_files:
        try:
            data = pd.read_csv(path, usecols=["time", "volume"])
            pd.to_datetime(data["time"])
        except (OSError, ValueError) as error:
            print(f"Skipping {path.name}: {error}")
            continue

        volume = data["volume"]
        row_count = max(len(volume), 1)
        missing_pct = round(volume.isna().sum() / row_count * 100, 2)
        zero_pct = round(volume.eq(0).sum() / row_count * 100, 2)
        if missing_pct <= MAX_MISSING_PCT and zero_pct <= MAX_ZERO_PCT:
            retained.append(path)

    reference_ids = {
        path.stem for path in selected_dir.glob("*.csv") if not path.stem.endswith("_new")
    }
    retained_ids = {path.stem for path in retained}
    print(f"Station selection: {len(retained)} retained out of {len(raw_files)}")
    print(
        f"Reference selection: {len(retained_ids & reference_ids)} matched, "
        f"{len(retained_ids - reference_ids)} extra, "
        f"{len(reference_ids - retained_ids)} excluded"
    )
    return retained


def impute_station(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    data["time"] = pd.to_datetime(data["time"])
    data = data.sort_values("time").reset_index(drop=True)

    for column in IMPUTE_COLUMNS:
        values = data[column].interpolate(method="linear", limit=5, limit_direction="both")
        # Each lag is one more day's worth of five-minute rows.
        lags = pd.concat(
            [values.shift(STEPS_PER_DAY * day) for day in range(1, HISTORY_DAYS + 1)],
            axis=1,
        )
        data[column] = values.fillna(lags.mean(axis=1))
    return data


def aggregate_hourly(imputed_path: Path) -> pd.DataFrame:
    data = pd.read_csv(imputed_path, parse_dates=["time"]).set_index("time")
    data["price"] = data["s_price"] + data["e_price"]
    hourly = data.resample("1h").agg({"price": "mean", "volume": "sum", "busy": "mean"})
    hourly["busy"] = hourly["busy"].round().astype(int)
    return hourly.reset_index()


def write_joint_files(hourly_paths: list[Path], hourly_dir: Path) -> pd.DataFrame:
    station_frames = []
    volumes = []
    for path in hourly_paths:
        hourly = pd.read_csv(path, parse_dates=["time"])
        station_frames.append(hourly.assign(station_id=path.stem))
        volumes.append(hourly.set_index("time")["volume"].rename(path.stem))

    joint_volume = pd.concat(volumes, axis=1).sort_index()
    joint_volume.to_csv(hourly_dir / "joint_hourly_volume.csv", index_label="time")

    joint = pd.concat(station_frames, ignore_index=True).sort_values(["station_id", "time"])
    joint.to_csv(hourly_dir / "joint_hourly.csv", index=False)
    return joint


def add_weather(joint: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    temperature = pd.read_csv(data_dir / "weather_central.csv", usecols=["time", "T"])
    temperature = temperature.rename(columns={"time": "timestamp", "T": "temperature_2m_c"})
    temperature["timestamp"] = pd.to_datetime(temperature["timestamp"])

    wind_rain = load_and_clean_weather_data(
        data_dir / "weather_wind_rain.csv",
        global_start=joint["time"].min(),
        global_end=joint["time"].max(),
        utc=False,
    )
    weather = temperature.merge(
        wind_rain[["timestamp", "rain_mm", "wind_speed_10m_km_h"]],
        on="timestamp",
        how="left",
    )

    stations = joint.rename(
        columns={"time": "timestamp", "TAZID": "zone", "station_id": "CBID", "volume": "energy"}
    )
    stations = stations.merge(weather, on="timestamp", how="left")
    stations["timestamp"] = stations["timestamp"].dt.tz_localize("Asia/Shanghai")
    stations["energy"] = stations["energy"].round(3)
    stations["CBID"] = stations["CBID"].astype("int64")
    return stations


def prepare_station_data(data_dir: Path, *, delete_excluded: bool = False) -> Path:
    stations_dir = data_dir / "stations"
    raw_dir = stations_dir / "charge_5min"
    hourly_dir = raw_dir / "hourly"
    raw_files = sorted(path for path in raw_dir.glob("*.csv") if not path.stem.endswith("_new"))
    retained = select_stations(raw_files, stations_dir / "charge_5min_selected")
    if not any(path.stem.isdigit() for path in retained):
        raise ValueError(f"No numeric station IDs passed the volume filters in {raw_dir}")

    station_info = pd.read_csv(
        stations_dir / "station_information.csv",
        usecols=["station_id", "TAZID", "charge_count"],
        dtype={"station_id": str},
    )[["station_id", "TAZID", "charge_count"]]

    hourly_dir.mkdir(exist_ok=True)
    hourly_paths = []
    stations_with_missing_values = set()
    for path in retained:
        print(f"Processing station {path.stem}")
        imputed = impute_station(path)
        imputed_path = path.with_stem(f"{path.stem}_new")
        imputed.to_csv(imputed_path, index=False)
        if imputed[REQUIRED_VALUE_COLUMNS].isna().any().any():
            stations_with_missing_values.add(path.stem)
            continue

        hourly_path = hourly_dir / path.name
        aggregate_hourly(imputed_path).to_csv(hourly_path, index=False)
        if path.stem.isdigit():
            hourly_paths.append(hourly_path)

    print(
        f"Excluded {len(stations_with_missing_values)} stations with remaining "
        f"missing volume or price values: {sorted(stations_with_missing_values)}"
    )
    if not hourly_paths:
        raise ValueError(f"No numeric stations with complete volume and price data in {raw_dir}")

    joint = write_joint_files(hourly_paths, hourly_dir)
    joint = joint.merge(station_info, on="station_id", how="left")
    joint.to_csv(hourly_dir / "joint_hourly_with_taz.csv", index=False)

    stations = add_weather(joint, data_dir)
    output_path = data_dir.parent / "chinese_public_data_stations.parquet"
    stations.to_parquet(output_path, index=False)
    print(f"Saved {stations['CBID'].nunique()} stations to {output_path}")

    if delete_excluded:
        retained_ids = {path.stem for path in retained} - stations_with_missing_values
        excluded_files = [
            path for path in raw_dir.glob("*.csv")
            if path.stem.removesuffix("_new") not in retained_ids
        ]
        for path in excluded_files:
            path.unlink()
        print(f"Deleted {len(excluded_files)} excluded station CSVs.")

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Chinese public data directory containing stations and weather CSVs",
    )
    parser.add_argument(
        "--delete-excluded",
        action="store_true",
        help="Delete excluded stations' raw and _new CSVs after writing the Parquet output",
    )
    args = parser.parse_args()
    prepare_station_data(args.data_dir, delete_excluded=True)


if __name__ == "__main__":
    main()
