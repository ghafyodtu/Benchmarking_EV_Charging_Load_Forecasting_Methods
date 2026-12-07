from __future__ import annotations
import pandas as pd
from pathlib import Path


def load_other_ev_data(
    file_path: str | Path,
    cbid_col: str = "CBID",
    timestamp_col: str = "timestamp",
    *,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
) -> tuple[
    dict[str, pd.DataFrame],
    pd.DataFrame | None,
    pd.DataFrame | None,
]:
    """
    Load and separate EV, weather, and price data for a bounded interval.

    Parameters
    ----------
    file_path : str or Path
        Path to the EV dataset.
    cbid_col : str, default="CBID"
        Column identifying each charging station.
    timestamp_col : str, default="timestamp"
        Timestamp column shared by the datasets.
    start_date : str or pandas.Timestamp
        Required inclusive lower bound. Pass a timezone-naive value.
    end_date : str or pandas.Timestamp
        Required exclusive upper bound. Pass a timezone-naive value.

    Returns
    -------
    cbid_ts_dict : dict[str, pandas.DataFrame]
        EV data grouped by CBID.
    weather_df : pandas.DataFrame or None
        Available weather columns with timestamp, or None if no weather
        columns are present.
    price_df : pandas.DataFrame or None
        Price data with timestamp, or None if the price column is absent.
    """

    weather_cols = [
        "temperature_2m_c",
        "rain_mm",
        "wind_speed_10m_km_h",
    ]

    df1 = pd.read_parquet(file_path)
    df1[timestamp_col] = pd.to_datetime(df1[timestamp_col])

    if (start_date is None) != (end_date is None):
        raise ValueError(
            "Specify both start_date and end_date, or neither."
        )

    available_weather_cols = [
        col for col in weather_cols
        if col in df1.columns
    ]
    if available_weather_cols:
        weather_df = df1[
            [timestamp_col, *available_weather_cols]
        ].copy()

        df1 = df1.drop(columns=available_weather_cols)
    else:
        weather_df = None

    if "price" in df1.columns:
        price_df = df1[[timestamp_col, "price"]].copy()
        df1 = df1.drop(columns="price")
    else:
        price_df = None

    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)

    if df1[timestamp_col].dt.tz is not None:
        start_date = start_date.tz_localize(df1[timestamp_col].dt.tz)
        end_date = end_date.tz_localize(df1[timestamp_col].dt.tz)

    if start_date is not None:
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)

        df1 = df1.loc[
            (df1[timestamp_col] >= start_date)
            & (df1[timestamp_col] < end_date)
        ].reset_index(drop=True)
        if price_df is not None:
            price_df = price_df.loc[
                (price_df[timestamp_col] >= start_date)
                & (price_df[timestamp_col] < end_date)
            ].reset_index(drop=True)
            price_df = (
                price_df.groupby(timestamp_col)
                .mean()
                .reset_index()
            )

        if weather_df is not None:
            weather_df = weather_df.loc[
                (weather_df[timestamp_col] >= start_date)
                & (weather_df[timestamp_col] < end_date)
            ].reset_index(drop=True)
            weather_df = (
                weather_df.groupby(timestamp_col)
                .mean()
                .reset_index()
            )

    cbid_ts_dict = {
        cbid: group.reset_index(drop=True)
        for cbid, group in df1.groupby(cbid_col)
    }
    return cbid_ts_dict, weather_df, price_df
