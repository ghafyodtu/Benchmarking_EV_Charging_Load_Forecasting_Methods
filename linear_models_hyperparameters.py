import gc
from linear_models import DLinearForecaster
import numpy as np
import optuna
import torch
from linear_models import NLinearForecaster
from codecarbon import EmissionsTracker


def sample_dlinear_params(
    trial,
):

    return {

        "kernel_size":
            trial.suggest_categorical(
                "kernel_size",
                [3, 7, 13, 25, 49],
            ),

        "const_init":
            trial.suggest_categorical(
                "const_init",
                [True, False],
            ),

        "batch_size":
            trial.suggest_categorical(
                "batch_size",
                [16, 32, 64],
            ),
    }


def objective_dlinear(
    trial,
    realizations,
    dlinear_parameters,
):

    params = (
        dlinear_parameters.copy()
    )

    params.update(
        sample_dlinear_params(
            trial
        )
    )

    rmse_values = []

    for realization in realizations:

        forecaster = None

        try:

            forecaster = (
                DLinearForecaster(
                    **params
                )
            )

            results = (
                forecaster
                .run_validation(
                    realization
                )
            )

            rmse_values.append(
                float(
                    results[
                        "validation"
                    ][
                        "metrics"
                    ][
                        "rmse"
                    ]
                )
            )

        except RuntimeError as error:

            error_message = (
                str(error).lower()
            )

            if (
                "out of memory"
                in error_message
            ):

                raise (
                    optuna.TrialPruned(
                        "Trial exceeded "
                        "available memory."
                    )
                ) from error

            raise

        finally:

            if forecaster is not None:
                del forecaster

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return float(
        np.mean(rmse_values)
    )


def tune_dlinear(
    dataframes_dict,
    n_trials=20,
    num_realizations=1,
    h=24,
    input_size=24,
    signal_column="energy",
    timestamp_column="timestamp",
    freq="h",
    hist_exog_list=None,
    futr_exog_list=None,
    learning_rate=0.001,
    loss="mse",
    epochs=120,
    patience=10,
    nr_epochs_val_period=1,
    verbose=0,
    enable_progress_bar=False,
    random_seed=42,
):

    tracker = EmissionsTracker(
        save_to_file=False,
        log_level="error",
    )

    tracker.start()

    dlinear_parameters = {

        "h":
            h,

        "input_size":
            input_size,

        "signal_column":
            signal_column,

        "timestamp_column":
            timestamp_column,

        "freq":
            freq,

        "hist_exog_list":
            hist_exog_list,

        "futr_exog_list":
            futr_exog_list,

        # Keep False when using covariates.
        "shared_weights":
            False,

        "learning_rate":
            learning_rate,

        "loss":
            loss,

        "epochs":
            epochs,

        "patience":
            patience,

        "nr_epochs_val_period":
            nr_epochs_val_period,

        "verbose":
            verbose,

        "enable_progress_bar":
            enable_progress_bar,

        "random_seed":
            random_seed,
    }

    if num_realizations < 1:
        raise ValueError(
            "num_realizations must "
            "be at least 1."
        )

    best_params_dict = {}

    for (
        aggregation_level,
        realizations,
    ) in dataframes_dict.items():

        tuning_realizations = [

            realization.copy()

            for realization
            in realizations[
                :min(
                    num_realizations,
                    len(realizations),
                )
            ]
        ]

        sampler = (
            optuna.samplers.TPESampler(

                seed=random_seed,

                n_startup_trials=max(
                    int(
                        n_trials / 4
                    ),
                    3,
                ),
            )
        )

        study = (
            optuna.create_study(

                direction="minimize",

                sampler=sampler,

                study_name=(
                    "dlinear_"
                    f"{aggregation_level}"
                ),
            )
        )

        study.optimize(

            lambda trial:
                objective_dlinear(

                    trial=trial,

                    realizations=(
                        tuning_realizations
                    ),

                    dlinear_parameters=(
                        dlinear_parameters
                    ),
                ),

            n_trials=n_trials,

            gc_after_trial=True,

            show_progress_bar=False,
        )

        best_params = (
            dlinear_parameters.copy()
        )

        best_params.update(
            study.best_params
        )

        best_params_dict[
            aggregation_level
        ] = best_params

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    tracker.stop()

    time_dict = {

        "energy_consumed":
            round(
                tracker
                .final_emissions_data
                .energy_consumed
                * 1000,

                8,
            ),

        "time_spent":
            round(
                tracker
                .final_emissions_data
                .duration,

                8,
            ),
    }

    return (
        best_params_dict,
        time_dict,
    )


def sample_nlinear_params(
    trial,
):

    return {

        "const_init":
            trial.suggest_categorical(
                "const_init",
                [
                    True,
                    False,
                ],
            ),

        "batch_size":
            trial.suggest_categorical(
                "batch_size",
                [
                    16,
                    32,
                    64,
                ],
            ),
    }


def objective_nlinear(
    trial,
    realizations,
    nlinear_parameters,
):
    """
    Objective function for NLinear tuning.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Current Optuna trial.

    realizations : list of dicts
        Realizations used to evaluate each
        hyperparameter trial.

    nlinear_parameters : dict
        Fixed NLinear parameters.

    Returns
    -------
    float
        Mean validation RMSE across the
        selected realizations.
    """

    params = (
        nlinear_parameters.copy()
    )

    params.update(
        sample_nlinear_params(
            trial
        )
    )

    rmse_values = []

    for realization in realizations:

        forecaster = None

        try:

            forecaster = (
                NLinearForecaster(
                    **params
                )
            )

            results = (
                forecaster
                .run_validation(
                    realization
                )
            )

            rmse_values.append(
                float(
                    results[
                        "validation"
                    ][
                        "metrics"
                    ][
                        "rmse"
                    ]
                )
            )

        except RuntimeError as error:

            error_message = (
                str(error).lower()
            )

            if (
                "out of memory"
                in error_message
            ):

                raise optuna.TrialPruned(
                    "Trial exceeded "
                    "available memory."
                ) from error

            raise

        finally:

            if forecaster is not None:
                del forecaster

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return float(
        np.mean(rmse_values)
    )


def tune_nlinear(
    dataframes_dict,
    n_trials=20,
    num_realizations=1,
    h=24,
    input_size=24,
    signal_column="energy",
    timestamp_column="timestamp",
    freq="h",
    hist_exog_list=None,
    futr_exog_list=None,
    normalize=True,
    shared_weights=False,
    learning_rate=0.001,
    loss="mse",
    epochs=120,
    patience=10,
    nr_epochs_val_period=1,
    verbose=0,
    enable_progress_bar=False,
    random_seed=42,
):
    """
    Tune NLinear hyperparameters for each
    aggregation level.

    The first ``num_realizations`` realizations
    of each aggregation level are used during
    tuning.

    Each Optuna trial is evaluated on the full
    existing training split and validation split.
    No additional split is created.

    The mean validation RMSE across selected
    realizations is minimized.

    Parameters
    ----------
    dataframes_dict : dict
        Dictionary containing realizations for
        each aggregation level.

    n_trials : int, default=20
        Number of Optuna trials per aggregation
        level.

    num_realizations : int, default=1
        Number of realizations used to evaluate
        each trial.

    h : int, default=24
        Forecast horizon.

    learning_rate : float, default=0.001
        Learning rate.

    input_size : int, default=24
        Lookback length.

    signal_column : str, default="energy"
        Target column.

    timestamp_column : str, default="timestamp"
        Timestamp column.

    freq : str, default="h"
        Dataset frequency.

    hist_exog_list : list or None
        Historical exogenous variables.

    futr_exog_list : list or None
        Future-known exogenous variables.

    normalize : bool, default=True
        Whether to use NLinear's last-value
        normalization.

    shared_weights : bool, default=False
        Whether NLinear uses shared linear weights.

        Keep False when covariates are used.

    loss : str, default="mse"
        Training loss.

    epochs : int, default=100
        Maximum number of training epochs.

    patience : int, default=10
        Early-stopping patience.

    nr_epochs_val_period : int, default=1
        Number of epochs between validation
        evaluations.

    verbose : int, default=0
        Training verbosity.

    enable_progress_bar : bool, default=False
        Whether to show training progress.

    random_seed : int, default=42
        Random seed.

    Returns
    -------
    tuple

        best_params_dict : dict
            Best complete NLinear parameter
            dictionary for each aggregation level.

        time_dict : dict
            Total tuning energy consumption and
            elapsed time.
    """

    tracker = EmissionsTracker(
        save_to_file=False,
        log_level="error",
    )

    tracker.start()

    # --------------------------------------------------
    # Fixed model parameters
    # --------------------------------------------------

    nlinear_parameters = {

        "h": h,
        "input_size": input_size,

        "signal_column": signal_column,
        "timestamp_column": timestamp_column,
        "freq": freq,

        "hist_exog_list": hist_exog_list,
        "futr_exog_list": futr_exog_list,

        "normalize": normalize,
        "shared_weights": shared_weights,

        "learning_rate": learning_rate,

        "loss": loss,
        "epochs": epochs,
        "patience": patience,

        "nr_epochs_val_period":
            nr_epochs_val_period,

        "verbose": verbose,

        "enable_progress_bar":
            enable_progress_bar,

        "random_seed": random_seed,
    }

    # --------------------------------------------------
    # Checks
    # --------------------------------------------------

    if num_realizations < 1:

        raise ValueError(
            "num_realizations must be "
            "at least 1."
        )

    if (
        shared_weights
        and (
            hist_exog_list is not None
            or futr_exog_list is not None
        )
    ):

        raise ValueError(
            "shared_weights must be False "
            "when covariates are used."
        )

    best_params_dict = {}

    # --------------------------------------------------
    # Tune each aggregation level
    # --------------------------------------------------

    for (
        aggregation_level,
        realizations,
    ) in dataframes_dict.items():

        # ----------------------------------------------
        # Use complete existing realizations.
        # Do NOT truncate the training split.
        # ----------------------------------------------

        tuning_realizations = [

            realization.copy()

            for realization
            in realizations[
                :min(
                    num_realizations,
                    len(realizations),
                )
            ]
        ]

        # ----------------------------------------------
        # Optuna sampler
        # ----------------------------------------------

        sampler = (
            optuna.samplers.TPESampler(

                seed=random_seed,

                n_startup_trials=max(
                    int(
                        n_trials / 4
                    ),
                    3,
                ),
            )
        )

        study = (
            optuna.create_study(

                direction="minimize",

                sampler=sampler,

                study_name=(
                    "nlinear_"
                    f"{aggregation_level}"
                ),
            )
        )

        # ----------------------------------------------
        # Optimize
        # ----------------------------------------------

        study.optimize(

            lambda trial:
                objective_nlinear(

                    trial=trial,

                    realizations=(
                        tuning_realizations
                    ),

                    nlinear_parameters=(
                        nlinear_parameters
                    ),
                ),

            n_trials=n_trials,

            gc_after_trial=True,

            show_progress_bar=False,
        )

        # ----------------------------------------------
        # Complete best parameter dictionary
        # ----------------------------------------------

        best_params = (
            nlinear_parameters.copy()
        )

        best_params.update(
            study.best_params
        )

        best_params_dict[
            aggregation_level
        ] = best_params

        # ----------------------------------------------
        # Cleanup
        # ----------------------------------------------

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --------------------------------------------------
    # Tuning resource usage
    # --------------------------------------------------

    tracker.stop()

    time_dict = {

        "energy_consumed":
            round(
                tracker
                .final_emissions_data
                .energy_consumed
                * 1000,

                8,
            ),

        "time_spent":
            round(
                tracker
                .final_emissions_data
                .duration,

                8,
            ),
    }

    return (
        best_params_dict,
        time_dict,
    )
