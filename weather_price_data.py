import pandas as pd
import numpy as np


def merge_external_data(train_df1, h_weather=None, df_p_=None):
    """
    Optionally merges weather and price data with train_df1 on the 'timestamp' column.

    Parameters
    ----------
    train_df1 : pd.DataFrame
        DataFrame containing 'timestamp' column.
    h_weather : pd.DataFrame or None, optional
        Weather DataFrame containing 'timestamp' column.
    df_p_ : pd.DataFrame or None, optional
        Price DataFrame containing 'timestamp' column.

    Returns
    -------
    pd.DataFrame
        DataFrame with optional weather and price columns appended.
    """


    merged_df = train_df1.copy()
    merged_df["timestamp"] = pd.to_datetime(merged_df["timestamp"], utc=True)

    # Merge weather if provided
    if h_weather is not None:
        h_weather = h_weather.copy()
        h_weather = h_weather.fillna(0)
        h_weather["timestamp"] = pd.to_datetime(h_weather["timestamp"], utc=True)

        merged_df = pd.merge(merged_df, h_weather, on="timestamp", how="left")

    # Merge price if provided
    if df_p_ is not None:
        df_p_ = df_p_.copy()
        df_p_["timestamp"] = pd.to_datetime(df_p_["timestamp"], utc=True)

        merged_df = pd.merge(merged_df, df_p_, on="timestamp", how="left")

    return merged_df


def _add_ev_energy_sum(train_df_, cbid_ts_dict_, n=0, seed=43):
    """
    Add aggregated EV energy from n chargers to the substation time series.
    """

    rng = np.random.default_rng(seed)

    df1 = train_df_.copy()
    df1 = df1.drop(columns="energy_ev", errors="ignore")
    df1["timestamp"] = pd.to_datetime(df1["timestamp"], utc=True)

    available_ids = list(cbid_ts_dict_.keys())

    if n > len(available_ids):
        raise ValueError(f"Requested {n} chargers but only {len(available_ids)} available.")

    selected_ids = rng.choice(available_ids, size=n, replace=False) if n > 0 else []

    ev_sum = pd.Series(0.0, index=df1["timestamp"].unique())
    ev_sum.index = pd.to_datetime(ev_sum.index, utc=True)

    for cid in selected_ids:
        df_ev = cbid_ts_dict_[cid].copy()
        df_ev["timestamp"] = pd.to_datetime(df_ev["timestamp"], utc=True)

        s = df_ev.set_index("timestamp")["energy"]
        s = s.reindex(ev_sum.index, fill_value=0.0)

        ev_sum = ev_sum.add(s, fill_value=0.0)

    ev_sum = ev_sum.rename("energy_ev").reset_index().rename(columns={"index": "timestamp"})

    df1 = df1.merge(ev_sum, on="timestamp", how="left")

    df1["energy_ev"] = df1["energy_ev"].fillna(0)

    df1["energy_tot"] = df1["energy"] + df1["energy_ev"]

    return df1




def load_and_clean_weather_data(
        hourly_path,
        global_start="2023-01-01 14:00:00+00:00",
        global_end="2024-12-31 13:00:00+00:00",
        resolution="1h",
        utc=True,
):
    """
    Loads, cleans, resamples, and scales hourly weather data from a CSV file.

    The dataset is filtered to a specified global time range, resampled to a
    desired temporal resolution, and numeric features are standardized using
    StandardScaler. Scaled features are appended to the DataFrame with a '_sc' suffix.

    Note: The fitted scaler is NOT returned.

    Parameters
    ----------
    hourly_path : str
        Path to the hourly weather CSV file.
    global_start : str or pandas.Timestamp, optional
        Start timestamp (inclusive) for filtering data (UTC).
        Default is "2023-01-01 14:00:00+00:00".
    global_end : str or pandas.Timestamp, optional
        End timestamp (inclusive) for filtering data (UTC).
        Default is "2024-12-31 13:00:00+00:00".
    resolution : str, optional
        Resampling frequency (e.g., '1h', '15min').
        Default is '1h'.
    utc : bool, optional
        if utc.

    Returns
    -------
    pandas.DataFrame
        Cleaned, filtered, resampled hourly weather data with additional
        scaled numeric columns (suffix '_sc').
    """

    from sklearn.preprocessing import StandardScaler

    def clean_columns(df):
        return (
            df.columns
            .str.strip()
            .str.lower()
            .str.replace(r"[^\w]", "_", regex=True)
            .str.replace("__+", "_", regex=True)
            .str.strip("_")
        )

    # Load hourly weather
    h_weather = pd.read_csv(hourly_path, skiprows=2)
    h_weather.columns = clean_columns(h_weather)

    h_weather['timestamp'] = pd.to_datetime(h_weather['time'], utc=utc)
    h_weather.drop(columns=['time'], inplace=True)

    # Apply global date range filter
    global_start = pd.to_datetime(global_start, utc=utc)
    global_end = pd.to_datetime(global_end, utc=utc)

    h_weather = h_weather[
        (h_weather['timestamp'] >= global_start) &
        (h_weather['timestamp'] <= global_end)
        ].reset_index(drop=True)

    # Set timestamp as index for resampling
    h_weather = h_weather.set_index('timestamp')

    # Resample and interpolate
    h_weather = (
        h_weather
        .resample(resolution)
        .interpolate(method='time')
    )
    h_weather = h_weather.drop(columns=['snowfall_cm'], errors='ignore')
    # Reset index back to column
    h_weather = h_weather.reset_index()
    return h_weather


def load_price_data(global_start, global_end, resolution="1h", file_path="data_sets/price/Elspotprices.csv"):
    # Read the CSV
    from sklearn.preprocessing import StandardScaler
    df_p_ = pd.read_csv(file_path, delimiter=";")

    # Filter for DK2
    df_p_ = df_p_[df_p_["PriceArea"] == "DK2"]

    # Keep only needed columns
    df_p_ = df_p_[["HourUTC", "SpotPriceDKK"]]
    df_p_["SpotPriceDKK"] = df_p_["SpotPriceDKK"].str.replace(",", ".", regex=False).astype(float)
    # Rename HourUTC -> timestamp
    df_p_ = df_p_.rename(columns={"HourUTC": "timestamp"})

    # Convert to datetime
    df_p_["timestamp"] = pd.to_datetime(df_p_["timestamp"], utc=True)

    # Sort by timestamp
    df_p_ = df_p_.sort_values("timestamp")

    # Filter by global_start and global_end
    df_p_ = df_p_[(df_p_["timestamp"] >= pd.to_datetime(global_start, utc=True)) &
                  (df_p_["timestamp"] <= pd.to_datetime(global_end, utc=True))]

    # Set index for resampling
    df_p_ = df_p_.set_index("timestamp")

    # ---- RESAMPLING ----
    df_p_ = df_p_.resample(resolution).interpolate(method="time")

    # Reset index back
    df_p_ = df_p_.reset_index()


    # Reset index
    df_p_ = df_p_.rename(columns={

        'SpotPriceDKK': 'price'
    })

    df_p_ = df_p_.reset_index(drop=True)

    return df_p_
