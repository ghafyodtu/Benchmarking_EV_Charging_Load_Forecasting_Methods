import gc
from codecarbon import EmissionsTracker
import optuna
import torch
from mlp_models import NHITSForecaster
from mlp_models import TiDEForecaster
import numpy as np


def sample_tide_params(
    trial,

):
    """
    Sample TiDE hyperparameters for an Optuna trial.
    """

    return {
        "hidden_size": trial.suggest_categorical(
            "hidden_size",
            [16, 32, 64, 128],
        ),
        "decoder_output_dim": (
            trial.suggest_categorical(
                "decoder_output_dim",
                [4, 8, 16, 32, 64, 128],
            )
        ),
        "temporal_decoder_dim": (
            trial.suggest_categorical(
                "temporal_decoder_dim",
                [16, 32, 64, 128],
            )
        ),
        "num_encoder_layers": trial.suggest_int(
            "num_encoder_layers",
            1,
            3,
        ),
        "num_decoder_layers": trial.suggest_int(
            "num_decoder_layers",
            1,
            3,
        ),
        "temporal_width": trial.suggest_categorical(
            "temporal_width",
            [4, 8, 16, 32],
        ),
        "layernorm": trial.suggest_categorical(
            "layernorm",
            [True, False],
        ),
        "dropout": trial.suggest_float(
            "dropout",
            0.05,
            0.3,
            step=0.05,
        ),
        "windows_batch_size": (
            trial.suggest_categorical(
                "windows_batch_size",
                [256, 512, 1024],
            )
        ),
    }


def objective_tide(
        trial,
        realizations,
        tide_parameters,
):
    """
    Objective function for TiDE tuning.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Current Optuna trial.

    realizations : list of dicts
        Realizations used to evaluate each hyperparameter trial.

    tide_parameters : dict
        Fixed TiDE parameters.

    Returns
    -------
    float
        Mean validation RMSE across the selected realizations.
    """

    params = tide_parameters.copy()

    params.update(
        sample_tide_params(
            trial=trial,
        )
    )

    rmse_values = []

    for realization in realizations:

        forecaster = None

        try:
            forecaster = TiDEForecaster(
                **params
            )

            results = forecaster.run_validation(
                realization
            )

            rmse_values.append(
                float(
                    results[
                        "validation"
                    ]["metrics"]["rmse"]
                )
            )

        except RuntimeError as error:
            error_message = str(error).lower()

            if "out of memory" in error_message:
                raise optuna.TrialPruned(
                    "Trial exceeded available memory."
                ) from error

            raise

        finally:
            if forecaster is not None:
                del forecaster

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return np.mean(rmse_values)


def tune_tide(
    sequences_dict,
    n_trials=20,
    num_realizations=1,
    h=24,
    learning_rate=0.001,
    input_size=24,
    signal_column="energy",
    timestamp_column="timestamp",
    freq="h",
    hist_exog_list=None,
    futr_exog_list=None,
    max_steps=1000,
    early_stop_patience_steps=10,
    val_check_steps=50,
    batch_size=32,
    valid_batch_size=None,
    inference_windows_batch_size=1024,
    scaler_type="identity",
    loss="mse",
    exclude_insample_y=False,
    num_lr_decays=-1,
    verbose=0,
    enable_progress_bar=False,
    random_seed=42,
):
    """
    Tune TiDE hyperparameters for each aggregation level.

    The first ``num_realizations`` realizations of each aggregation level
    are used during tuning. Each Optuna trial is evaluated across all selected
    realizations using their full training splits, and their mean validation
    RMSE is minimized.

    Parameters
    ----------
    sequences_dict : dict
        Mapping from aggregation level to realizations with DataFrame splits.

    n_trials : int, default=20
        Number of Optuna trials per aggregation level.

    num_realizations : int, default=1
        Number of realizations used to evaluate each Optuna trial.

    h : int, default=24
        Forecast horizon.

    learning_rate : float, default=0.001
        Learning rate used during model training.

    input_size : int, default=24
        Number of historical timesteps used as model input.

    signal_column : str, default="energy"
        Target column.

    timestamp_column : str, default="timestamp"
        Timestamp column.

    freq : str, default="h"
        Dataset frequency.

    hist_exog_list : list or None, default=None
        Historical exogenous variables.

    futr_exog_list : list or None, default=None
        Future-known exogenous variables.

    max_steps : int, default=1000
        Maximum number of training steps per trial.

    early_stop_patience_steps : int, default=10
        Number of validation checks without improvement before
        early stopping.

    val_check_steps : int, default=50
        Number of training steps between validation checks.

    batch_size : int, default=32
        Training batch size.

    valid_batch_size : int or None, default=None
        Validation batch size.

    inference_windows_batch_size : int, default=1024
        Number of inference windows processed per batch.

    scaler_type : str, default="identity"
        Internal NeuralForecast scaling method.

    loss : str, default="mse"
        Training loss.

    exclude_insample_y : bool, default=False
        Whether to exclude the insample target from the model inputs.

    num_lr_decays : int, default=-1
        Number of scheduled learning-rate reductions.

    verbose : int, default=0
        NeuralForecast verbosity.

    enable_progress_bar : bool, default=False
        Whether to display the training progress bar.

    random_seed : int, default=42
        Seed used by Optuna and TiDE.

    Returns
    -------
    tuple
        Best parameter dictionary and tuning information.

        best_params_dict : dict
            Complete best TiDE parameter dictionary for each
            aggregation level.

        time_dict : dict
            Energy consumed and total time spent during tuning.
    """
    tracker = EmissionsTracker(
        save_to_file=False,
        log_level="error",
    )
    tracker.start()

    tide_parameters = {
        "h": h,
        "learning_rate": learning_rate,
        "input_size": input_size,
        "signal_column": signal_column,
        "timestamp_column": timestamp_column,
        "freq": freq,
        "hist_exog_list": hist_exog_list,
        "futr_exog_list": futr_exog_list,
        "max_steps": max_steps,
        "early_stop_patience_steps": (
            early_stop_patience_steps
        ),
        "val_check_steps": val_check_steps,
        "batch_size": batch_size,
        "valid_batch_size": valid_batch_size,
        "inference_windows_batch_size": (
            inference_windows_batch_size
        ),
        "scaler_type": scaler_type,
        "loss": loss,
        "exclude_insample_y": (
            exclude_insample_y
        ),
        "num_lr_decays": num_lr_decays,
        "verbose": verbose,
        "enable_progress_bar": (
            enable_progress_bar
        ),
        "random_seed": random_seed,
    }

    if num_realizations < 1:
        raise ValueError(
            "num_realizations must be at least 1."
        )

    best_params_dict = {}

    for aggregation_level, realizations in (sequences_dict.items()):

        tuning_realizations = []

        for realization in realizations[:min(num_realizations, len(realizations))]:
            tuning_realizations.append(realization.copy())

        sampler = optuna.samplers.TPESampler(
            seed=random_seed,
            n_startup_trials=max(int(n_trials / 4), 1))

        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
            study_name=(
                f"tide_{aggregation_level}"
            ),
        )

        study.optimize(
            lambda trial: objective_tide(
                trial=trial,
                realizations=tuning_realizations,
                tide_parameters=tide_parameters,
            ),
            n_trials=n_trials,
            gc_after_trial=True,
            show_progress_bar=False,
        )

        best_params = tide_parameters.copy()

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
    time_dict = {"energy_consumed": round(tracker.final_emissions_data.energy_consumed * 1000, 8),
                 "time_spent": round(tracker.final_emissions_data.duration, 8),
                 }
    return best_params_dict, time_dict


def sample_nhits_params(
    trial,
):
    """
    Sample NHITS hyperparameters for one Optuna trial.
    """

    stack_configurations = {
        "fine": {
            "n_pool_kernel_size": [2, 1, 1],
            "n_freq_downsample": [4, 2, 1],
        },
        "balanced": {
            "n_pool_kernel_size": [2, 2, 1],
            "n_freq_downsample": [4, 2, 1],
        },
        "coarse": {
            "n_pool_kernel_size": [4, 2, 1],
            "n_freq_downsample": [8, 4, 1],
        },
    }

    block_configurations = {
        "light": [1, 1, 1],
        "coarse_extra": [2, 1, 1],
        "fine_extra": [1, 1, 2],
    }

    stack_configuration = trial.suggest_categorical(
        "stack_configuration",
        list(stack_configurations),
    )

    block_configuration = trial.suggest_categorical(
        "block_configuration",
        list(block_configurations),
    )

    mlp_width = trial.suggest_categorical(
        "mlp_width",
        [32, 64],
    )

    stack_parameters = stack_configurations[
        stack_configuration
    ]

    return {
        "stack_types": [
            "identity",
            "identity",
            "identity",
        ],
        "n_blocks": block_configurations[
            block_configuration
        ],
        "mlp_units": [
            [mlp_width, mlp_width],
            [mlp_width, mlp_width],
            [mlp_width, mlp_width],
        ],
        "n_pool_kernel_size": stack_parameters[
            "n_pool_kernel_size"
        ],
        "n_freq_downsample": stack_parameters[
            "n_freq_downsample"
        ],

        "dropout_prob_theta": trial.suggest_float(
            "dropout_prob_theta",
            0.05,
            0.25,
            step=0.05,
        ),
        "windows_batch_size": trial.suggest_categorical(
            "windows_batch_size",
            [256, 512, 1024],
        ),
    }


def objective_nhits(
        trial,
        realizations,
        nhits_parameters,
):
    """
    Objective function for NHITS tuning.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Current Optuna trial.

    realizations : list of dicts
        Realizations used to evaluate each hyperparameter trial.

    nhits_parameters : dict
        Fixed NHITS parameters.

    Returns
    -------
    float
        Mean validation RMSE across the selected realizations.
    """

    params = nhits_parameters.copy()

    params.update(
        sample_nhits_params(
            trial=trial,
        )
    )

    rmse_values = []

    for realization in realizations:

        forecaster = None

        try:
            forecaster = NHITSForecaster(
                **params
            )

            results = forecaster.run_validation(
                realization
            )

            rmse_values.append(
                float(
                    results[
                        "validation"
                    ]["metrics"]["rmse"]
                )
            )

        except RuntimeError as error:
            error_message = str(error).lower()

            if "out of memory" in error_message:
                raise optuna.TrialPruned(
                    "Trial exceeded available memory."
                ) from error

            raise

        finally:
            if forecaster is not None:
                del forecaster

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return np.mean(rmse_values)


def tune_nhits(
    sequences_dict,
    n_trials=20,
    num_realizations=1,
    h=24,
    learning_rate=.001,
    input_size=24,
    activation="ReLU",
    pooling_mode="MaxPool1d",
    interpolation_mode="linear",
    signal_column="energy",
    timestamp_column="timestamp",
    freq="h",
    hist_exog_list=None,
    futr_exog_list=None,
    max_steps=1000,
    early_stop_patience_steps=10,
    val_check_steps=50,
    batch_size=32,
    valid_batch_size=None,
    inference_windows_batch_size=1024,
    scaler_type="identity",
    loss="mse",
    exclude_insample_y=False,
    num_lr_decays=-1,
    verbose=0,
    enable_progress_bar=False,
    random_seed=42,
):

    """
    Tune NHITS hyperparameters for each aggregation level.

    The first ``num_realizations`` realizations of each aggregation level
    are used during tuning. Each Optuna trial is evaluated across all selected
    realizations using their full training splits, and their mean validation
    RMSE is minimized.

    Parameters
    ----------
    sequences_dict : dict
        Mapping from aggregation level to realizations with DataFrame splits.

    n_trials : int, default=20
        Number of Optuna trials per aggregation level.

    num_realizations : int, default=1
        Number of realizations used to evaluate each Optuna trial.

    h : int, default=24
        Forecast horizon.

    learning_rate : float, default=0.001
        Learning rate used during model training.

    input_size : int, default=24
        Number of historical timesteps used as model input.

    activation : str, default="ReLU"
        Activation function used in the NHITS MLP blocks.

    pooling_mode : str, default="MaxPool1d"
        Pooling operation used by NHITS.

    interpolation_mode : str, default="linear"
        Interpolation method used to reconstruct the forecast.

    signal_column : str, default="energy"
        Target column.

    timestamp_column : str, default="timestamp"
        Timestamp column.

    freq : str, default="h"
        Dataset frequency.

    hist_exog_list : list or None, default=None
        Historical exogenous variables.

    futr_exog_list : list or None, default=None
        Future-known exogenous variables.

    max_steps : int, default=1000
        Maximum number of training steps per trial.

    early_stop_patience_steps : int, default=10
        Number of validation checks without improvement before
        early stopping.

    val_check_steps : int, default=50
        Number of training steps between validation checks.

    batch_size : int, default=32
        Training batch size.

    valid_batch_size : int or None, default=None
        Validation batch size.

    inference_windows_batch_size : int, default=1024
        Number of inference windows processed per batch.

    scaler_type : str, default="identity"
        Internal NeuralForecast scaling method.

    loss : str, default="mse"
        Training loss.

    exclude_insample_y : bool, default=False
        Whether to exclude the insample target from the model inputs.

    num_lr_decays : int, default=-1
        Number of scheduled learning-rate reductions.

    verbose : int, default=0
        NeuralForecast verbosity.

    enable_progress_bar : bool, default=False
        Whether to display the training progress bar.

    random_seed : int, default=42
        Seed used by Optuna and NHITS.

    Returns
    -------
    tuple
        Best parameter dictionary and tuning information.

        best_params_dict : dict
            Complete best NHITS parameter dictionary for each
            aggregation level.

        time_dict : dict
            Energy consumed and total time spent during tuning.
    """

    tracker = EmissionsTracker(
        save_to_file=False,
        log_level="error",
    )
    tracker.start()

    nhits_parameters = {
        "h": h,
        "input_size": input_size,
        "learning_rate": learning_rate,
        "pooling_mode": pooling_mode,
        "interpolation_mode": interpolation_mode,
        "activation": activation,
        "signal_column": signal_column,
        "timestamp_column": timestamp_column,
        "freq": freq,
        "hist_exog_list": hist_exog_list,
        "futr_exog_list": futr_exog_list,
        "max_steps": max_steps,
        "early_stop_patience_steps": (
            early_stop_patience_steps
        ),
        "val_check_steps": val_check_steps,
        "batch_size": batch_size,
        "valid_batch_size": valid_batch_size,
        "inference_windows_batch_size": (
            inference_windows_batch_size
        ),
        "scaler_type": scaler_type,
        "loss": loss,
        "exclude_insample_y": exclude_insample_y,
        "num_lr_decays": num_lr_decays,
        "verbose": verbose,
        "enable_progress_bar": enable_progress_bar,
        "random_seed": random_seed,
    }
    stack_configurations = {
        "fine": {
            "n_pool_kernel_size": [2, 1, 1],
            "n_freq_downsample": [4, 2, 1],
        },
        "balanced": {
            "n_pool_kernel_size": [2, 2, 1],
            "n_freq_downsample": [4, 2, 1],
        },
        "coarse": {
            "n_pool_kernel_size": [4, 2, 1],
            "n_freq_downsample": [8, 4, 1],
        },
    }

    block_configurations = {
        "light": [1, 1, 1],
        "coarse_extra": [2, 1, 1],
        "fine_extra": [1, 1, 2],
    }

    best_params_dict = {}

    if num_realizations < 1:
        raise ValueError(
            "num_realizations must be at least 1."
        )

    for aggregation_level, realizations in (
        sequences_dict.items()
    ):
        tuning_realizations = []

        for realization in realizations[:min(num_realizations, len(realizations))]:
            tuning_realizations.append(realization.copy())

        sampler = optuna.samplers.TPESampler(
            seed=random_seed,
            n_startup_trials=max(int(n_trials / 4), 1))

        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
            study_name=(
                f"nhits_{aggregation_level}"
            ),
        )

        study.optimize(
            lambda trial: objective_nhits(
                trial=trial,
                realizations=tuning_realizations,
                nhits_parameters=nhits_parameters,
            ),
            n_trials=n_trials,
            gc_after_trial=True,
            show_progress_bar=False,
        )

        best_trial_params = study.best_params.copy()

        stack_configuration = best_trial_params.pop(
            "stack_configuration"
        )

        block_configuration = best_trial_params.pop(
            "block_configuration"
        )

        mlp_width = best_trial_params.pop(
            "mlp_width"
        )

        best_params = nhits_parameters.copy()
        best_params.update(best_trial_params)

        best_params.update(
            {
                "stack_types": [
                    "identity",
                    "identity",
                    "identity",
                ],
                "n_blocks": block_configurations[
                    block_configuration
                ],
                "mlp_units": [
                    [mlp_width, mlp_width],
                    [mlp_width, mlp_width],
                    [mlp_width, mlp_width],
                ],
                "n_pool_kernel_size": (
                    stack_configurations[
                        stack_configuration
                    ]["n_pool_kernel_size"]
                ),
                "n_freq_downsample": (
                    stack_configurations[
                        stack_configuration
                    ]["n_freq_downsample"]
                ),
            }
        )

        best_params_dict[
            aggregation_level
        ] = best_params

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    tracker.stop()
    time_dict = {"energy_consumed": round(tracker.final_emissions_data.energy_consumed * 1000, 8),
                 "time_spent": round(tracker.final_emissions_data.duration, 8),
                 }
    return best_params_dict, time_dict
