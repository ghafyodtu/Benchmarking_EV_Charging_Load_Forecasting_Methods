import numpy as np
import pandas as pd
from training_datasets import prepare_training_dataframe


def remove_timezone_keep_local_time(values):
    """
    Remove timezone information without changing displayed clock values.
    """
    values = pd.to_datetime(values)

    if isinstance(values, pd.Series):
        if values.dt.tz is not None:
            return values.dt.tz_localize(None)
        return values

    if isinstance(values, pd.DatetimeIndex):
        if values.tz is not None:
            return values.tz_localize(None)
        return values

    if isinstance(values, pd.Timestamp):
        if values.tzinfo is not None:
            return values.tz_localize(None)
        return values

    return values


def get_chronological_split_positions(
        n_samples,
        val_fraction=0.1,
        test_fraction=0.2,
):
    """
    Return chronological train, validation, and test boundaries.

    Resulting order:

        train -> validation -> test
    """
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1.")

    if not 0 <= test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")

    if val_fraction + test_fraction >= 1:
        raise ValueError(
            "val_fraction + test_fraction must be smaller than 1."
        )

    n_val = int(n_samples * val_fraction)
    n_test = int(n_samples * test_fraction)
    n_train = n_samples - n_val - n_test

    if n_train < 1:
        raise ValueError("The train set would be empty.")

    if val_fraction > 0 and n_val < 1:
        raise ValueError("The validation set would be empty.")

    if test_fraction > 0 and n_test < 1:
        raise ValueError("The test set would be empty.")

    train_end = n_train
    val_end = n_train + n_val

    return train_end, val_end


def prepare_dataset_realizations(
        cbid_ts_dict,
        num_evs,
        aggregation,
        h_weather=None,
        df_p=None,
        base_seed=43,
        timestamp_col="timestamp",
        signal_column="energy",
        make_average=True
):
    """
    Generate independent training DataFrame realizations.

    Parameters
    ----------
    cbid_ts_dict : dict[str, pd.DataFrame]
        Dictionary containing EV time-series DataFrames.

    num_evs : int
        Number of EVs used to generate each realization.

    aggregation : int
        Number of independent realizations to generate.

    h_weather : pd.DataFrame, optional
        Hourly weather data passed to
        ``prepare_training_dataframe``.

    df_p : pd.DataFrame, optional
        Electricity price data passed to
        ``prepare_training_dataframe``.

    base_seed : int, default=43
        Base random seed. Each realization uses
        ``base_seed + realization_index``.

    timestamp_col : str, default="timestamp"
        Name of the timestamp column in each generated DataFrame.
    signal_column : str, default="energy"
        Name of the main column which is the target signal for the forecasting.

    make_average : bool, default True
        Divide the target signal by the number of chargers in the realization.
    Returns
    -------
    list[pd.DataFrame]
        List of independently generated realization DataFrames.
        Each DataFrame has a reset index and a timezone-naive
        timestamp column.
    """

    if num_evs < 1:
        raise ValueError("num_evs must be at least 1.")

    if aggregation < 1:
        raise ValueError("aggregation must be at least 1.")

    first_df = next(iter(cbid_ts_dict.values()))
    first_df["timestamp"] = pd.to_datetime(first_df["timestamp"])
    start_time = first_df["timestamp"].min()
    end_time = first_df["timestamp"].max()

    realizations = []

    for realization_index in range(aggregation):

        df = prepare_training_dataframe(
            cbid_ts_dict=cbid_ts_dict,
            start_time=start_time,
            end_time=end_time,
            h_weather=h_weather,
            df_p=df_p,
            num_evs=num_evs,
            seed=base_seed + realization_index,
        ).copy()

        if timestamp_col not in df.columns:
            raise KeyError(
                f"Timestamp column '{timestamp_col}' is missing "
                f"from realization {realization_index}."
            )

        df[timestamp_col] = remove_timezone_keep_local_time(
            df[timestamp_col]
        )
        df = df.reset_index(drop=True)
        for col in df.select_dtypes(include="number").columns:
            df[col] = df[col].fillna(
                df[col].rolling(window=5, center=True, min_periods=1).mean()
            )
        if make_average:
            df[signal_column] = df[signal_column]/num_evs
        realizations.append(df)

    return realizations


def prepare_multi_scale_realizations(
        cbid_ts_dict,
        num_evs_list,
        aggregation_list,
        h_weather=None,
        df_p=None,
        base_seed=43,
        timestamp_col="timestamp",
        signal_column="energy",
        make_average=True
):
    """
    Generate independent dataset realizations for multiple EV levels.

    Parameters
    ----------
    cbid_ts_dict : dict[str, pd.DataFrame]
        Dictionary containing the prepared EV time-series DataFrames
        used by ``prepare_training_dataframe``.

    num_evs_list : sequence[int]
        Number of EVs used for each dataset level.

        Each value is paired with the aggregation count at the same
        position in ``aggregation_list``.

    aggregation_list : sequence[int]
        Number of independent realizations to generate for each EV
        level.

        Must have the same length as ``num_evs_list``.

    h_weather : pd.DataFrame, optional
        Hourly weather data passed to
        ``prepare_dataset_realizations``.

    df_p : pd.DataFrame, optional
        Electricity price data passed to
        ``prepare_dataset_realizations``.

    base_seed : int, default=43
        Base random seed passed to each call of
        ``prepare_dataset_realizations``.

        Within each EV level, realization ``i`` uses
        ``base_seed + i``.

    timestamp_col : str, default="timestamp"
        Name of the timestamp column in each generated DataFrame.

    signal_column : str, default="energy"
        Name of the main column which is the target signal for the forecasting.

    make_average : bool, default True
        Divide the target signal by the number of chargers in the realization.

    Returns
    -------
    dict[int, list[pd.DataFrame]]
        Dictionary mapping each number of EVs to its corresponding
        list of independently generated realization DataFrames.

        For example, if ``num_evs_list=[5, 10]`` and
        ``aggregation_list=[40, 20]``, the output contains:

        ``realizations[5]``
            List containing 40 DataFrames generated using 5 EVs.

        ``realizations[10]``
            List containing 20 DataFrames generated using 10 EVs.

    Raises
    ------
    ValueError
        If ``num_evs_list`` and ``aggregation_list`` do not have
        the same length.
    """

    if len(num_evs_list) != len(aggregation_list):
        raise ValueError(
            "num_evs_list and aggregation_list must have the same length."
        )

    realizations = {}

    for num_evs, aggregation in zip(
            num_evs_list,
            aggregation_list,
    ):

        realizations[num_evs] = prepare_dataset_realizations(
            cbid_ts_dict=cbid_ts_dict,
            num_evs=num_evs,
            aggregation=aggregation,
            h_weather=h_weather,
            df_p=df_p,
            base_seed=base_seed,
            timestamp_col=timestamp_col,
            signal_column=signal_column,
            make_average=make_average
        )

    return realizations


def split_multi_scale_realizations(
        realizations_dict,
        train_fraction=0.70,
        validation_fraction=0.15,
        drop_columns=None,
        timestamp_column="timestamp",
        split_hour=15,
):
    """
    Chronologically split every realization into train, validation,
    and test sets.

    The requested train/validation fractions are approximate.
    Split boundaries are moved to timestamps occurring at the
    specified hour.

    The beginning of the complete realization is also trimmed so
    that the training set starts at the specified hour.

    Parameters
    ----------
    realizations_dict : dict
        Dictionary where each key is an aggregation level and each
        value is a list of realization DataFrames.

    train_fraction : float, default=0.70
        Approximate fraction assigned to training.

    validation_fraction : float, default=0.15
        Approximate fraction assigned to validation.

    drop_columns : list, optional
        Columns to remove before splitting.

    timestamp_column : str, default="timestamp"
        Name of the timestamp column.

    split_hour : int, default=15
        Hour at which train, validation, and test sets must start.

        For example, ``split_hour=15`` corresponds to 15:00.

    Returns
    -------
    dict
        Dictionary preserving aggregation levels and realization order.
    """

    if train_fraction <= 0:
        raise ValueError(
            "train_fraction must be greater than 0."
        )

    if validation_fraction < 0:
        raise ValueError(
            "validation_fraction cannot be negative."
        )

    if (
            train_fraction
            + validation_fraction
            >= 1
    ):
        raise ValueError(
            "train_fraction + validation_fraction "
            "must be less than 1."
        )

    if not 0 <= split_hour <= 23:
        raise ValueError(
            "split_hour must be between 0 and 23."
        )

    split_realizations_dict = {}

    for (
            aggregation_level,
            realizations,
    ) in realizations_dict.items():

        split_realizations = []

        for realization_df in realizations:

            df = realization_df.copy()

            # --------------------------------------------------
            # Drop unwanted columns
            # --------------------------------------------------

            if drop_columns:
                df = df.drop(
                    columns=drop_columns,
                    errors="ignore",
                )

            if timestamp_column not in df.columns:
                raise KeyError(
                    f"'{timestamp_column}' column "
                    "not found in realization."
                )

            # --------------------------------------------------
            # Ensure timestamps are datetime and chronological
            # --------------------------------------------------

            df[timestamp_column] = pd.to_datetime(
                df[timestamp_column]
            )

            df = (
                df
                .sort_values(timestamp_column)
                .reset_index(drop=True)
            )

            # --------------------------------------------------
            # Candidate split locations
            #
            # Require exactly HH:00:00.
            # --------------------------------------------------

            aligned_mask = (
                    (
                            df[timestamp_column].dt.hour
                            == split_hour
                    )
                    &
                    (
                            df[timestamp_column].dt.minute
                            == 0
                    )
                    &
                    (
                            df[timestamp_column].dt.second
                            == 0
                    )
            )

            aligned_indices = np.flatnonzero(
                aligned_mask.to_numpy()
            )

            if len(aligned_indices) < 3:
                raise ValueError(
                    "Not enough timestamps at "
                    f"{split_hour:02d}:00 to create "
                    "train, validation, and test sets."
                )

            # --------------------------------------------------
            # Make training start at first available 15:00
            # --------------------------------------------------

            first_start = aligned_indices[0]

            df = (
                df.iloc[first_start:]
                .copy()
                .reset_index(drop=True)
            )

            # Recalculate aligned indices because dataframe
            # indices changed after trimming.
            aligned_mask = (
                    (
                            df[timestamp_column].dt.hour
                            == split_hour
                    )
                    &
                    (
                            df[timestamp_column].dt.minute
                            == 0
                    )
                    &
                    (
                            df[timestamp_column].dt.second
                            == 0
                    )
            )

            aligned_indices = np.flatnonzero(
                aligned_mask.to_numpy()
            )

            n_rows = len(df)

            # --------------------------------------------------
            # Desired boundaries based on approximate ratios
            # --------------------------------------------------

            target_validation_start = int(
                n_rows * train_fraction
            )

            target_test_start = int(
                n_rows
                * (
                        train_fraction
                        + validation_fraction
                )
            )

            # --------------------------------------------------
            # Find closest 15:00 boundary to training target
            # --------------------------------------------------

            validation_candidates = (
                aligned_indices[
                    aligned_indices > 0
                    ]
            )

            if len(validation_candidates) == 0:
                raise ValueError(
                    "Could not find a valid validation "
                    f"boundary at {split_hour:02d}:00."
                )

            validation_start = (
                validation_candidates[
                    np.argmin(
                        np.abs(
                            validation_candidates
                            - target_validation_start
                        )
                    )
                ]
            )

            # --------------------------------------------------
            # Find closest 15:00 boundary to test target,
            # but it must occur after validation starts.
            # --------------------------------------------------

            test_candidates = (
                aligned_indices[
                    aligned_indices
                    > validation_start
                    ]
            )

            if len(test_candidates) == 0:
                raise ValueError(
                    "Could not find a valid test "
                    f"boundary at {split_hour:02d}:00."
                )

            test_start = (
                test_candidates[
                    np.argmin(
                        np.abs(
                            test_candidates
                            - target_test_start
                        )
                    )
                ]
            )

            # --------------------------------------------------
            # Split
            # --------------------------------------------------

            train_df = (
                df.iloc[
                :validation_start
                ]
                .copy()
                .reset_index(drop=True)
            )

            validation_df = (
                df.iloc[
                validation_start:test_start
                ]
                .copy()
                .reset_index(drop=True)
            )

            test_df = (
                df.iloc[
                test_start:
                ]
                .copy()
                .reset_index(drop=True)
            )

            split_realizations.append(
                {
                    "train": train_df,
                    "validation": validation_df,
                    "test": test_df,
                }
            )

        split_realizations_dict[
            aggregation_level
        ] = split_realizations

    return split_realizations_dict


from sklearn.preprocessing import StandardScaler


def fit_multi_scale_scalers(
    split_realizations_dict,
    excluded_columns=None,
):
    """
    Fit a StandardScaler for each realization using only its training split.

    Parameters
    ----------
    split_realizations_dict : dict
        Output from split_multi_scale_realizations().

    excluded_columns : list, optional
        Columns to exclude from standardization.

    Returns
    -------
    dict
        Fitted scalers and the columns standardized for every realization.
    """

    if excluded_columns is None:
        excluded_columns = []

    if "timestamp" not in excluded_columns:
        excluded_columns.append("timestamp")

    scalers_dict = {}

    for aggregation_level, realizations in split_realizations_dict.items():

        realization_scalers = []

        for realization_splits in realizations:

            train_df = realization_splits["train"]

            columns_to_scale = [
                column
                for column in train_df.columns
                if column not in excluded_columns
            ]

            scaler = StandardScaler()
            scaler.fit(train_df[columns_to_scale])

            realization_scalers.append(
                {
                    "scaler": scaler,
                    "scaled_columns": columns_to_scale,
                }
            )

        scalers_dict[aggregation_level] = realization_scalers

    return scalers_dict


def scale_multi_scale_splits(split_realizations_dict, scalers_dict,):
    """
    Apply fitted scalers to all train, validation, and test splits.

    Only columns selected during scaler fitting are transformed.
    Excluded columns remain unchanged.

    Parameters
    ----------
    split_realizations_dict : dict
        Output from split_multi_scale_realizations().

    scalers_dict : dict
        Output from fit_multi_scale_scalers().

    Returns
    -------
    dict
        The same dictionary with all split DataFrames scaled in place.
    """

    for aggregation_level, realizations in split_realizations_dict.items():

        for realization_index, realization_splits in enumerate(realizations):

            scaler_info = scalers_dict[aggregation_level][realization_index]

            scaler = scaler_info["scaler"]
            scaled_columns = scaler_info["scaled_columns"]

            for split_name in ["train", "validation", "test"]:

                split_df = realization_splits[split_name]

                split_df.loc[:, scaled_columns] = scaler.transform(
                    split_df[scaled_columns]
                )

    return split_realizations_dict


def create_sequences(
    split_realizations_dict,
    history_length,
    origin_hour,
    energy_column,
    forecast_horizon=24,
    timestamp_column="timestamp",
):
    """
    Create input-output sequences for all aggregation levels and realizations.

    For each train, validation, and test split, sliding windows are generated
    using a fixed history length and forecast horizon. Each input sequence
    contains both historical observations and known future features, while the
    future energy values are masked. The corresponding forecast horizon is
    extracted as the target sequence.

    Parameters
    ----------
    split_realizations_dict : dict
        Dictionary of scaled train, validation, and test splits organized by
        aggregation level and realization.

    history_length : int
        Number of historical time steps included in each input sequence.

    forecast_horizon : int
        Number of future time steps to predict.

    origin_hour : int
        Hour of day used as the forecast origin.

    energy_column : str
        Name of the target energy column.

    timestamp_column : str, default="timestamp"
        Name of the timestamp column.

    Returns
    -------
    dict
        Sequence dictionary organized as:

            aggregation_level
                └── realization
                    └── split ── train, test, validation
                        ├── X
                        ├── y
                        ├── origin_timestamps
                        ├── feature_columns
                        └── energy_signal

        where

        - X : ndarray, shape (samples, history_length + forecast_horizon, n_features)
            Input sequences containing historical observations and known future
            features. Future values of the energy feature are masked.

        - y : ndarray, shape (samples, forecast_horizon)
            Target energy sequences.

        - origin_timestamps : ndarray, shape (samples,)
            Timestamp corresponding to each forecast origin.

        - feature_columns : list of str
            Ordered feature names corresponding to the last dimension of `X`.

        - energy_signal : ndarray
            Continuous energy signal covering the timeline represented by all
            generated sequences within the split.
    """
    sequences_dict = {}

    for aggregation_level, realizations in split_realizations_dict.items():
        realization_sequences = []

        for realization_splits in realizations:
            split_sequences = {}

            for split_name, df in realization_splits.items():
                feature_columns = [
                    column
                    for column in df.columns
                    if column != timestamp_column
                ]

                values = df[feature_columns].to_numpy(dtype=np.float32)
                timestamps = df[timestamp_column]
                energy_index = feature_columns.index(energy_column)

                origin_indices = np.flatnonzero(
                    timestamps.dt.hour.to_numpy() == origin_hour
                )

                # Keep only origins with complete past and future windows.
                origin_indices = origin_indices[
                    (origin_indices >= history_length)
                    & (origin_indices + forecast_horizon <= len(df))
                ]

                X = np.empty(
                    (
                        len(origin_indices),
                        history_length + forecast_horizon,
                        len(feature_columns),
                    ),
                    dtype=np.float32,
                )

                y = np.empty(
                    (len(origin_indices), forecast_horizon),
                    dtype=np.float32,
                )

                for sample_index, origin_index in enumerate(origin_indices):
                    start = origin_index - history_length
                    end = origin_index + forecast_horizon

                    X[sample_index] = values[start:end]
                    y[sample_index] = values[
                        origin_index:end,
                        energy_index,
                    ]

                # Hide future energy from the model.
                X[:, history_length:, energy_index] = 0.0

                start = origin_indices[0] - history_length
                end = origin_indices[-1] + forecast_horizon
                energy_signal = values[
                                start:end,
                                energy_index,
                                ].copy()

                split_sequences[split_name] = {
                    "X": X,
                    "y": y,
                    "origin_timestamps": timestamps.iloc[
                        origin_indices
                    ].to_numpy(),
                    "feature_columns": feature_columns,
                    "energy_signal": energy_signal,
                }

            realization_sequences.append(split_sequences)

        sequences_dict[aggregation_level] = realization_sequences

    return sequences_dict


def summarize_sequences(
    sequences_dict,
    show_feature_columns=False,
):
    """Validate sequence entries and print one summary per aggregation."""

    required_keys = {
        "X",
        "y",
        "origin_timestamps",
        "feature_columns",
        "energy_signal",
    }

    def validate_split(
        split_data,
        aggregation_level,
        realization_index,
        split_name,
    ):
        location = (
            f"aggregation {aggregation_level}, "
            f"realization {realization_index}, "
            f"split '{split_name}'"
        )

        if set(split_data.keys()) != required_keys:
            missing = required_keys - set(split_data.keys())
            unexpected = set(split_data.keys()) - required_keys

            raise ValueError(
                f"Invalid keys in {location}. "
                f"Missing: {sorted(missing)}. "
                f"Unexpected: {sorted(unexpected)}."
            )

        X = split_data["X"]
        y = split_data["y"]
        origin_timestamps = split_data["origin_timestamps"]
        feature_columns = list(split_data["feature_columns"])
        energy_signal = split_data["energy_signal"]

        if X.ndim != 3:
            raise ValueError(
                f"X must be 3D in {location}; got shape {X.shape}."
            )

        if y.ndim != 2:
            raise ValueError(
                f"y must be 2D in {location}; got shape {y.shape}."
            )

        if origin_timestamps.ndim != 1:
            raise ValueError(
                f"origin_timestamps must be 1D in {location}; "
                f"got shape {origin_timestamps.shape}."
            )

        if energy_signal.ndim != 1:
            raise ValueError(
                f"energy_signal must be 1D in {location}; "
                f"got shape {energy_signal.shape}."
            )

        n_samples = X.shape[0]

        if y.shape[0] != n_samples:
            raise ValueError(
                f"X and y sample counts differ in {location}: "
                f"{n_samples} != {y.shape[0]}."
            )

        if origin_timestamps.shape[0] != n_samples:
            raise ValueError(
                f"X and origin_timestamps sample counts differ in "
                f"{location}: {n_samples} != "
                f"{origin_timestamps.shape[0]}."
            )

        if X.shape[2] != len(feature_columns):
            raise ValueError(
                f"X contains {X.shape[2]} features but "
                f"feature_columns contains {len(feature_columns)} "
                f"names in {location}."
            )

        return {
            "X_shape": X.shape,
            "y_shape": y.shape,
            "timestamps_shape": origin_timestamps.shape,
            "energy_signal_shape": energy_signal.shape,
            "feature_columns": feature_columns,
        }

    print("Sequence Dictionary Structure")
    print("=" * 60)
    print("sequences_dict")
    print("└── aggregation_level")
    print("    └── realization")
    print("        └── split")
    print("            ├── X")
    print("            ├── y")
    print("            ├── origin_timestamps")
    print("            ├── feature_columns")
    print("            └── energy_signal")

    expected_splits = None

    for aggregation_level, realizations in sequences_dict.items():

        if not realizations:
            raise ValueError(
                f"Aggregation {aggregation_level} has no realizations."
            )

        reference_realization = realizations[0]
        aggregation_splits = list(reference_realization.keys())

        if expected_splits is None:
            expected_splits = aggregation_splits
        elif aggregation_splits != expected_splits:
            raise ValueError(
                f"Split names or order differ in aggregation "
                f"{aggregation_level}. Expected {expected_splits}, "
                f"got {aggregation_splits}."
            )

        reference_summary = {}

        for split_name, split_data in reference_realization.items():
            reference_summary[split_name] = validate_split(
                split_data=split_data,
                aggregation_level=aggregation_level,
                realization_index=0,
                split_name=split_name,
            )

        for realization_index, realization in enumerate(
            realizations[1:],
            start=1,
        ):
            realization_splits = list(realization.keys())

            if realization_splits != aggregation_splits:
                raise ValueError(
                    f"Split names or order differ in aggregation "
                    f"{aggregation_level}, realization "
                    f"{realization_index}. Expected "
                    f"{aggregation_splits}, got "
                    f"{realization_splits}."
                )

            for split_name, split_data in realization.items():
                summary = validate_split(
                    split_data=split_data,
                    aggregation_level=aggregation_level,
                    realization_index=realization_index,
                    split_name=split_name,
                )

                reference = reference_summary[split_name]

                if summary["X_shape"] != reference["X_shape"]:
                    raise ValueError(
                        f"X shape differs in aggregation "
                        f"{aggregation_level}, realization "
                        f"{realization_index}, split '{split_name}'. "
                        f"Expected {reference['X_shape']}, "
                        f"got {summary['X_shape']}."
                    )

                if summary["y_shape"] != reference["y_shape"]:
                    raise ValueError(
                        f"y shape differs in aggregation "
                        f"{aggregation_level}, realization "
                        f"{realization_index}, split '{split_name}'. "
                        f"Expected {reference['y_shape']}, "
                        f"got {summary['y_shape']}."
                    )

                if (
                    summary["timestamps_shape"]
                    != reference["timestamps_shape"]
                ):
                    raise ValueError(
                        f"origin_timestamps shape differs in "
                        f"aggregation {aggregation_level}, "
                        f"realization {realization_index}, "
                        f"split '{split_name}'. Expected "
                        f"{reference['timestamps_shape']}, got "
                        f"{summary['timestamps_shape']}."
                    )

                if (
                    summary["energy_signal_shape"]
                    != reference["energy_signal_shape"]
                ):
                    raise ValueError(
                        f"energy_signal shape differs in aggregation "
                        f"{aggregation_level}, realization "
                        f"{realization_index}, split '{split_name}'. "
                        f"Expected "
                        f"{reference['energy_signal_shape']}, got "
                        f"{summary['energy_signal_shape']}."
                    )

                if (
                    summary["feature_columns"]
                    != reference["feature_columns"]
                ):
                    raise ValueError(
                        f"Feature names or order differ in "
                        f"aggregation {aggregation_level}, "
                        f"realization {realization_index}, "
                        f"split '{split_name}'."
                    )

        print("\n" + "=" * 60)
        print(f"Aggregation Level: {aggregation_level}")
        print(f"Realizations: {len(realizations)}")
        print("-" * 60)

        for split_name, summary in reference_summary.items():
            X_shape = summary["X_shape"]
            y_shape = summary["y_shape"]
            signal_length = summary["energy_signal_shape"][0]

            print(
                f"{split_name:<12}"
                f"samples={X_shape[0]:<5} "
                f"sequence={X_shape[1]:<4} "
                f"features={X_shape[2]:<3} "
                f"horizon={y_shape[1]:<3} "
                f"signal={signal_length}"
            )

            if show_feature_columns:
                print(
                    f"    feature_columns: "
                    f"{summary['feature_columns']}"
                )

    print("\nAll aggregations and realizations are consistent.")


def extract_realization(
    sequences_dict,
    aggregation_level,
    realization_index,
):

    """
    Extract a single realization from the sequence dictionary.

    Parameters
    ----------
    sequences_dict : dict
        Sequence dictionary organized as:
            aggregation_level
                └── realization
                    └── split
                        ├── X
                        ├── y
                        ├── origin_timestamps
                        ├── feature_columns
                        └── energy_signal

    aggregation_level : int
        Aggregation level to extract.

    realization_index : int
        Index of the realization within the selected aggregation level.

    Returns
    -------
    dict
        Dictionary containing the train, validation, and test splits for
        the selected realization.

    Raises
    ------
    KeyError
        If the aggregation level does not exist or required splits are
        missing.

    TypeError
        If `realization_index` is not an integer.

    IndexError
        If `realization_index` is outside the valid range.
    """

    if aggregation_level not in sequences_dict:
        raise KeyError(
            f"Aggregation level {aggregation_level} was not found. "
            f"Available levels: {list(sequences_dict.keys())}"
        )

    realizations = sequences_dict[aggregation_level]

    if not isinstance(realization_index, int):
        raise TypeError("realization_index must be an integer.")

    if not 0 <= realization_index < len(realizations):
        raise IndexError(
            f"Realization index {realization_index} is out of range "
            f"for aggregation {aggregation_level}. "
            f"Available indices: 0 to {len(realizations) - 1}."
        )

    realization = realizations[realization_index]

    required_splits = {
        "train",
        "validation",
        "test",
    }

    missing_splits = required_splits - set(realization.keys())

    if missing_splits:
        raise KeyError(
            f"Aggregation {aggregation_level}, realization "
            f"{realization_index} is missing splits: "
            f"{sorted(missing_splits)}."
        )
    return realization


def prepare_forecasting_data(
        raw_data_list,
        weather_data_list,
        price_data_list,
        dataset_tags,
        aggregation_levels,
        realization_counts,
        history_length=24,
        forecast_origin=13,
        forecast_horizon=24,
        signal_column="energy",
        train_fraction=0.70,
        validation_fraction=0.15,
        make_average=True,
        drop_columns=None,
        excluded_columns=None,
):
    """
    Prepare continuous and sequence-based forecasting datasets for
    multiple dataset types.

    ``aggregation_levels`` and ``realization_counts`` are dataset-specific
    dictionaries keyed by dataset tag.
    """

    n_datasets = len(dataset_tags)

    if not (
        len(raw_data_list)
        == len(weather_data_list)
        == len(price_data_list)
        == n_datasets
    ):
        raise ValueError(
            "raw_data_list, weather_data_list, "
            "price_data_list, and dataset_tags "
            "must have the same length."
        )

    if len(set(dataset_tags)) != n_datasets:
        raise ValueError(
            "dataset_tags must contain unique values."
        )

    # --------------------------------------------------
    # Validate dataset-specific aggregation configuration
    # --------------------------------------------------

    for dataset_tag in dataset_tags:

        if dataset_tag not in aggregation_levels:
            raise KeyError(
                f"No aggregation levels defined for "
                f"dataset '{dataset_tag}'."
            )

        if dataset_tag not in realization_counts:
            raise KeyError(
                f"No realization counts defined for "
                f"dataset '{dataset_tag}'."
            )

        if (
            len(aggregation_levels[dataset_tag])
            != len(realization_counts[dataset_tag])
        ):
            raise ValueError(
                f"aggregation_levels and realization_counts "
                f"must have the same length for "
                f"dataset '{dataset_tag}'."
            )

    prepared_data = {}

    for (
        raw_data,
        weather_data,
        price_data,
        dataset_tag,
    ) in zip(
        raw_data_list,
        weather_data_list,
        price_data_list,
        dataset_tags,
    ):

        print(
            f"\nPreparing dataset: {dataset_tag}"
        )

        dataset_aggregation_levels = (
            aggregation_levels[dataset_tag]
        )

        dataset_realization_counts = (
            realization_counts[dataset_tag]
        )

        # ----------------------------------------------
        # Create aggregation-level realizations
        # ----------------------------------------------

        r1 = prepare_multi_scale_realizations(
            raw_data,
            dataset_aggregation_levels,
            dataset_realization_counts,
            weather_data,
            price_data,
            make_average=make_average,
        )

        # ----------------------------------------------
        # Train / validation / test split
        # ----------------------------------------------

        r2 = split_multi_scale_realizations(
            r1,
            train_fraction=train_fraction,
            validation_fraction=validation_fraction,
            drop_columns=drop_columns,
            split_hour=forecast_origin,
        )

        # ----------------------------------------------
        # Fit scalers
        # ----------------------------------------------

        scalers = fit_multi_scale_scalers(
            r2,
            excluded_columns=excluded_columns,
        )

        # ----------------------------------------------
        # Scale continuous DataFrames
        # ----------------------------------------------

        rdfs = scale_multi_scale_splits(
            r2,
            scalers,
        )

        # ----------------------------------------------
        # Create sequences
        # ----------------------------------------------

        rsq = create_sequences(
            rdfs,
            history_length=history_length,
            origin_hour=forecast_origin,
            energy_column=signal_column,
            forecast_horizon=forecast_horizon,
        )
        for aggregation_level in rdfs:

            for realization_index in range(
                    len(rdfs[aggregation_level])
            ):
                scaler_info = scalers[
                    aggregation_level
                ][realization_index]

                scaler = scaler_info["scaler"]

                scaled_columns = scaler_info[
                    "scaled_columns"
                ]

                energy_index = scaled_columns.index(
                    signal_column
                )

                # Convert per-charger scaling statistics back to aggregate units.
                energy_multiplier = int(aggregation_level) if make_average else 1
                energy_scaler = {
                    "mean": float(scaler.mean_[energy_index]) * energy_multiplier,
                    "std": float(scaler.scale_[energy_index]) * energy_multiplier,
                }

                # Continuous representation
                rdfs[
                    aggregation_level
                ][realization_index][
                    "energy_scaler"
                ] = energy_scaler.copy()

                # Sequence representation
                rsq[
                    aggregation_level
                ][realization_index][
                    "energy_scaler"
                ] = energy_scaler.copy()


        prepared_data[dataset_tag] = {
            "dataframes": rdfs,
            "sequences": rsq,
        }

    return prepared_data

