"""Reconstruct hourly Dutch EV charging data and join local weather."""

import argparse
from pathlib import Path

import pandas as pd

from weather_price_data import load_and_clean_weather_data


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data_sets" / "EV_data" / "dutch_data"
SESSIONS_FILENAME = "202410DatasetEVOfficeParking_v0.csv"
WEATHER_FILENAME = "open-meteo-52.06N5.13E10m.csv"
OUTPUT_FILENAME = "dutch_data_stations.parquet"
LOCAL_TIMEZONE = "Europe/Amsterdam"
START_TIMESTAMP = pd.Timestamp("2023-01-01", tz="UTC")
MAX_HOURLY_ENERGY = 22.0
ONE_HOUR = pd.Timedelta(hours=1)
SESSION_COLUMNS = ["start_datetime", "total_energy", "evse_uid"]


def load_sessions(path: Path) -> pd.DataFrame:
    sessions = pd.read_csv(path, sep=";", usecols=SESSION_COLUMNS)[SESSION_COLUMNS]
    sessions["total_energy"] = sessions["total_energy"].round(2)
    sessions["start_datetime"] = (
        pd.to_datetime(sessions["start_datetime"])
        .dt.tz_localize(LOCAL_TIMEZONE)
        .dt.tz_convert("UTC")
    )
    return sessions.loc[sessions["start_datetime"] >= START_TIMESTAMP].dropna()


def reconstruct_hourly(sessions: pd.DataFrame) -> pd.DataFrame:
    records = []
    for start, energy, station_id in sessions.itertuples(index=False, name=None):
        timestamp = start.floor("h")
        remaining = float(energy)
        while remaining > 0:
            allocated = min(MAX_HOURLY_ENERGY, remaining)
            records.append((timestamp, station_id, allocated))
            remaining -= allocated
            timestamp += ONE_HOUR

    if not records:
        raise ValueError("No charging sessions with positive energy after the start-date filter")

    sparse = pd.DataFrame(records, columns=["timestamp", "CBID", "energy"])
    hourly_energy = sparse.groupby(["timestamp", "CBID"])["energy"].sum()
    hours = pd.date_range(
        sessions["start_datetime"].min().floor("h"),
        sparse["timestamp"].max(),
        freq="h",
    )
    station_ids = sorted(sessions["evse_uid"].unique())
    full_index = pd.MultiIndex.from_product([station_ids, hours], names=["CBID", "timestamp"])
    hourly = (
        hourly_energy.reorder_levels(["CBID", "timestamp"])
        .reindex(full_index, fill_value=0)
        .reset_index()[["timestamp", "CBID", "energy"]]
    )

    # Each station occupies one contiguous block of hours. Carry excess forward
    # within that block and discard any excess beyond its last hour.
    energy = hourly["energy"].to_numpy(copy=True)
    for start in range(0, len(energy), len(hours)):
        end = start + len(hours)
        for index in range(start, end):
            if energy[index] > MAX_HOURLY_ENERGY:
                excess = energy[index] - MAX_HOURLY_ENERGY
                energy[index] = MAX_HOURLY_ENERGY
                if index + 1 < end:
                    energy[index + 1] += excess
    hourly["energy"] = energy
    return hourly


def join_weather(hourly: pd.DataFrame, path: Path) -> pd.DataFrame:
    weather = load_and_clean_weather_data(
        path,
        global_start=hourly["timestamp"].min(),
        global_end=hourly["timestamp"].max(),
        utc=True,
    )
    stations = hourly.merge(
        weather[["timestamp", "temperature_2m_c", "rain_mm", "wind_speed_10m_km_h"]],
        on="timestamp",
        how="left",
    )
    stations["timestamp"] = stations["timestamp"].dt.tz_convert(LOCAL_TIMEZONE)
    return stations


def prepare_station_data(data_dir: Path) -> Path:
    sessions = load_sessions(data_dir / SESSIONS_FILENAME)
    hourly = reconstruct_hourly(sessions)
    stations = join_weather(hourly, data_dir / WEATHER_FILENAME)

    output_path = data_dir / OUTPUT_FILENAME
    stations.to_parquet(output_path, index=False)
    print(f"Saved {len(stations):,} hourly rows for {stations['CBID'].nunique()} stations to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing the Dutch charging sessions and weather CSVs",
    )
    args = parser.parse_args()
    prepare_station_data(args.data_dir)


if __name__ == "__main__":
    main()
