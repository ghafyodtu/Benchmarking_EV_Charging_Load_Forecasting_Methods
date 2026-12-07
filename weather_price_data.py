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
