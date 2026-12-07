import pandas as pd
import numpy as np


def prepare_training_dataframe(
    cbid_ts_dict,
    start_time,
    end_time,
    h_weather=None,
    df_p=None,
    num_evs=0,
    seed=42,
):
    """
    Build the final training dataframe for a specific substation.

    Parameters
    ----------
    cbid_ts_dict : dict
        Dictionary of EV charger time series.
    start_time : pd.Timestamp
        Required inclusive start of the hourly grid.
    end_time : pd.Timestamp
        Required exclusive end of the hourly grid.

    h_weather : pd.DataFrame, optional
        Weather dataframe.
    df_p : pd.DataFrame, optional
        Price dataframe.
    num_evs : int
        Number of EV chargers to sample.
    seed : int
        Random seed.

    Returns
    -------
    train_df : pd.DataFrame
        Hourly aggregate energy, calendar features, and any supplied weather or price columns.
    """
    # Base substation data

    import pandas as pd

    # --------------------------------------------------
    # Infer start/end from EV data if not provided
    # --------------------------------------------------
    if start_time is None or end_time is None:

        # Take first dataframe from dict
        first_df = next(iter(cbid_ts_dict.values()))

        first_df["timestamp"] = pd.to_datetime(first_df["timestamp"])

        if start_time is None:
            start_time = first_df["timestamp"].min()

        if end_time is None:
            end_time = first_df["timestamp"].max()
    example_df = next(iter(cbid_ts_dict.values()))
    train_df = prepare_dataframe(example_df, start_date=start_time, end_date=end_time)

    # Add EV load
    train_df = add_ev_energy_sum(
            train_df,
            cbid_ts_dict,
            n=num_evs,
            seed=seed,
        )

    # Merge external data
    train_df = merge_external_data(train_df, h_weather, df_p)

    return train_df


def prepare_dataframe(dfs_dct, start_date, end_date):
    """
    Build an hourly grid with zero energy and local calendar features.

    Use the timezone of the input frame's timestamp column. Both bounds
    are required. The grid includes start_date and excludes end_date.
    """

    import pandas as pd
    import numpy as np
    import holidays

    # --------------------------------------------------
    # Zone config (auto-detect from timestamp column)
    # --------------------------------------------------
    tz_name = str(dfs_dct["timestamp"].dt.tz)

    if tz_name == "Europe/Copenhagen":
        holiday_calendar = holidays.Denmark()

    elif tz_name == "Asia/Shanghai":
        holiday_calendar = holidays.China()

    elif tz_name == "Europe/Amsterdam":
        holiday_calendar = holidays.Netherlands()

    else:
        raise ValueError(f"Unsupported timezone: {tz_name}")

    tz_df = tz_name

    timestamps = pd.date_range(
            start=start_date,
            end=end_date,
            freq="1h",
            inclusive="left",
            tz=tz_df
        )
    df1 = pd.DataFrame({
            "timestamp": timestamps,
            "energy": 0.0
        })

    # ---- FEATURES ----
    # Weekday
    df1['weekday'] = df1['timestamp'].dt.dayofweek / 6.0

    # # Month cyclic
    # month = df1['timestamp'].dt.month
    # df1['month_sin'] = np.sin(2 * np.pi * month / 12)
    # df1['month_cos'] = np.cos(2 * np.pi * month / 12)

    # Hour cyclic (with minutes)
    hour = df1['timestamp'].dt.hour + df1["timestamp"].dt.minute / 60
    df1['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    df1['hour_cos'] = np.cos(2 * np.pi * hour / 24)

    # Holidays
    df1['timestamp_local'] = df1['timestamp'].dt.tz_convert(tz_name)

    df1['is_holiday'] = (
        df1['timestamp_local'].dt.date.astype('datetime64[ns]').isin(holiday_calendar) |
        df1['timestamp_local'].dt.weekday.isin([5, 6])
    ).astype(int)
    df1 = df1.drop(columns=['timestamp_local'])

    # ---- FILTER ----
    df1 = df1[
        (df1['timestamp'] >= start_date) &
        (df1['timestamp'] < end_date)
    ].reset_index(drop=True)

    return df1


def add_ev_energy_sum(train_df_, cbid_ts_dict_, n=5, seed=42):
    """
    Sum energy from n random EV chargers and add to the grid time series,
    preserving all existing columns in train_df_.

    Parameters
    ----------
    train_df_ : DataFrame
        Must contain datetime-like 'timestamp' and numeric 'energy' columns.
    cbid_ts_dict_ : dict[str, DataFrame]
        Each value must have columns 'timestamp' and 'energy'.
    n : int, default=5
        Number of chargers to sample (without replacement).
    seed : int, default=42
        Random seed.

    Returns
    -------
    pandas.DataFrame
        Input columns with sampled charger energy added to the energy column.
    """
    from sklearn.preprocessing import StandardScaler
    use_utc = str(train_df_["timestamp"].dt.tz) == "UTC"
    rng = np.random.default_rng(seed)

    # Keep all columns; just ensure timestamp dtype (UTC)
    df1 = train_df_.copy()
    df1["timestamp"] = pd.to_datetime(df1["timestamp"], utc=use_utc, errors="coerce")

    # If sampling, guard against too-large n
    available_ids = list(cbid_ts_dict_.keys())
    if n > len(available_ids):
        raise ValueError(f"Requested n={n} chargers but only {len(available_ids)} available.")
    selected_ids = rng.choice(available_ids, size=n, replace=False) if n > 0 else []

    # Build EV energy sum as a Series indexed by timestamp (unique index after sum)
    ev_sum = pd.Series(0.0, index=df1["timestamp"].unique())
    ev_sum.index = pd.to_datetime(ev_sum.index, utc=use_utc)

    for cid in selected_ids:
        df_ev = cbid_ts_dict_[cid].copy()
        df_ev["timestamp"] = pd.to_datetime(df_ev["timestamp"], utc=use_utc, errors="coerce")
        s = df_ev.set_index("timestamp")["energy"]
        # Align to ev_sum's index; fill missing with 0
        s = s.reindex(ev_sum.index, fill_value=0.0)
        ev_sum = ev_sum.add(s, fill_value=0.0)

    # Merge EV sum back without dropping any columns
    ev_sum = ev_sum.rename("energy_ev").reset_index().rename(columns={"index": "timestamp"})
    df1 = df1.merge(ev_sum, on="timestamp", how="left")
    df1["energy_ev"] = df1["energy_ev"].fillna(0.0)
    # Compose totals & scale
    df1["energy"] = df1["energy"] + df1["energy_ev"]
    df1 = df1.drop(columns=["energy_ev"])
    return df1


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
    use_utc = str(train_df1["timestamp"].dt.tz) == "UTC"
    merged_df = train_df1.copy()
    merged_df["timestamp"] = pd.to_datetime(merged_df["timestamp"], utc=use_utc)

    # Merge weather if provided
    if h_weather is not None:
        h_weather = h_weather.copy()
        h_weather = h_weather.fillna(0)
        h_weather["timestamp"] = pd.to_datetime(h_weather["timestamp"], utc=use_utc)

        merged_df = pd.merge(merged_df, h_weather, on="timestamp", how="left")

    # Merge price if provided
    if df_p_ is not None:
        df_p_ = df_p_.copy()
        df_p_["timestamp"] = pd.to_datetime(df_p_["timestamp"], utc=use_utc)

        merged_df = pd.merge(merged_df, df_p_, on="timestamp", how="left")

    return merged_df

