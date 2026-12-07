import gc
from transformermodels import AutoformerForecaster
import optuna
import torch
from transformermodels import TFTForecaster
from codecarbon import EmissionsTracker
import numpy as np


def sample_tft_params(
    trial,
):
    """
    Sample TFT hyperparameters for an Optuna trial.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Current Optuna trial.
    Returns
    -------
    dict
        Sampled TFT hyperparameters.
    """

    return {

        "hidden_size": trial.suggest_categorical(
            "hidden_size",
            [32, 64],
        ),
        "n_head": trial.suggest_categorical(
            "n_head",
            [1, 2, 4],
        ),
        "n_rnn_layers": trial.suggest_categorical(
            "n_rnn_layers",
            [1, 2],
        ),
        "rnn_type": trial.suggest_categorical(
            "rnn_type",
            ["lstm", "gru"],
        ),
        "dropout": trial.suggest_float(
            "dropout",
            0.05,
            0.3,
            step=0.05,
        ),
        "attn_dropout": trial.suggest_float(
            "attn_dropout",
            0.05,
            0.25,
            step=0.05,
        ),


        "windows_batch_size": trial.suggest_categorical(
            "windows_batch_size",
            [64, 128, 256],
        ),
    }


def objective_tft(
        trial,
        realizations,
        tft_parameters,
):
    """
    Objective function for TFT hyperparameter tuning.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Current Optuna trial.

    realizations : list of dicts
        Realizations used to evaluate each hyperparameter trial.

    tft_parameters : dict
        Fixed TFT parameters.

    Returns
    -------
    float
        Mean validation RMSE across the selected realizations.
    """

    params = tft_parameters.copy()

    params.update(
        sample_tft_params(
            trial=trial,
        )
    )

    rmse_values = []

    for realization in realizations:

        forecaster = None

        try:
            forecaster = TFTForecaster(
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

        finally:
            if forecaster is not None:
                del forecaster

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return np.mean(rmse_values)


def tune_tft(
    sequences_dict,
    n_trials=20,
    num_realizations=1,
    h=24,
    input_size=24,
    signal_column="energy",
    timestamp_column="timestamp",
    learning_rate=0.001,
    freq="h",
    hist_exog_list=None,
    futr_exog_list=None,
    max_steps=1000,
    early_stop_patience_steps=10,
    val_check_steps=50,
    batch_size=32,
    valid_batch_size=None,
    inference_windows_batch_size=512,
    scaler_type="identity",
    loss="mse",
    grn_activation="ReLU",
    one_rnn_initial_state=False,
    verbose=0,
    enable_progress_bar=False,
    random_seed=42,
):
    """
    Tune TFT hyperparameters for every aggregation level.

    The first ``num_realizations`` realizations of each aggregation level are
    used during tuning. Each trial uses the full training split of each
    selected realization and minimizes their mean validation RMSE.

    Parameters
    ----------
    sequences_dict : dict
        Dictionary containing realizations for each
        aggregation level.
    n_trials : int, default=20
        Number of Optuna trials per aggregation level.
    num_realizations : int, default=1
        Number of realizations used to evaluate each Optuna trial.
    h : int, default=24
        Forecast horizon.
    input_size : int, default=24
        Similar to lookback.
    signal_column : str, default="energy"
        Target column.
    timestamp_column : str, default="timestamp"
        Timestamp column.
    learning_rate=0.001
        learning_rate
    freq : str, default="h"
        Data frequency.
    hist_exog_list : list or None
        Historical exogenous columns.
    futr_exog_list : list or None
        Future-known exogenous columns.
    max_steps : int, default=500
        Maximum optimization steps per trial.
    early_stop_patience_steps : int, default=5
        Validation checks without improvement before stopping.
    val_check_steps : int, default=50
        Training steps between validation checks.
    batch_size : int, default=32
        Number of series per batch.
    valid_batch_size : int or None
        Validation series batch size.
    inference_windows_batch_size : int, default=512
        Number of inference windows per batch.
    scaler_type : str, default="identity"
        NeuralForecast temporal scaler.
    loss : str, default="mse"
        Training loss.
    grn_activation : str, default="ELU"
        GRN activation.
    one_rnn_initial_state : bool, default=False
        Whether RNN layers share their initial state.
    verbose : int, default=0
        NeuralForecast verbosity.
    enable_progress_bar : bool, default=True
        Show training progress during tuning.
    random_seed : int, default=42
        Optuna and TFT random seed.

    Returns
    -------
    dict
        Best complete TFT parameter dictionary for each
        aggregation level.
    """
    tracker = EmissionsTracker(
        save_to_file=False,
        log_level="error",
    )
    tracker.start()

    tft_parameters = {
        "h": h,
        "input_size": input_size,
        "signal_column": signal_column,
        "timestamp_column": timestamp_column,
        "learning_rate": learning_rate,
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
        "grn_activation": grn_activation,
        "one_rnn_initial_state": (
            one_rnn_initial_state
        ),
        "verbose": verbose,
        "enable_progress_bar": enable_progress_bar,
        "random_seed": random_seed,
    }

    best_params_dict = {}

    for aggregation_level, realizations in (
        sequences_dict.items()
    ):
        tuning_realizations = [
            realization.copy()
            for realization in realizations[:num_realizations]
        ]

        sampler = optuna.samplers.TPESampler(
            seed=random_seed,
            n_startup_trials=max(
                int(n_trials / 4),
                3,
            ),
        )

        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
            study_name=(
                f"tft_{aggregation_level}"
            ),
        )

        study.optimize(
            lambda trial: objective_tft(
                trial=trial,
                realizations=tuning_realizations,
                tft_parameters=tft_parameters,
            ),
            n_trials=n_trials,
            gc_after_trial=True,
        )

        best_params = tft_parameters.copy()
        best_params.update(study.best_params)

        best_params_dict[aggregation_level] = (
            best_params
        )

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    tracker.stop()
    time_dict = {"energy_consumed": round(tracker.final_emissions_data.energy_consumed * 1000, 8),
                 "time_spent": round(tracker.final_emissions_data.duration, 8),
                 }
    return best_params_dict, time_dict


def sample_autoformer_params(
    trial):
    """
    Sample Autoformer hyperparameters for an Optuna trial.
    """

    return {
        "decoder_input_size_multiplier": (
            trial.suggest_categorical(
                "decoder_input_size_multiplier",
                [0.25, 0.5, 0.75],
            )
        ),
        "hidden_size": trial.suggest_categorical(
            "hidden_size",
            [32, 64],
        ),
        "n_head": trial.suggest_categorical(
            "n_head",
            [1, 2, 4],
        ),
        "conv_hidden_size": trial.suggest_categorical(
            "conv_hidden_size",
            [16, 32, 64],
        ),
        "encoder_layers": trial.suggest_int(
            "encoder_layers",
            1,
            3,
        ),
        "decoder_layers": trial.suggest_int(
            "decoder_layers",
            1,
            2,
        ),
        "moving_avg_window": trial.suggest_categorical(
            "moving_avg_window",
            [7, 13, 25],
        ),
        "factor": trial.suggest_categorical(
            "factor",
            [1, 3, 5],
        ),
        "dropout": trial.suggest_float(
            "dropout",
            0.05,
            0.25,
            step=0.05,
        ),
        "windows_batch_size": (
            trial.suggest_categorical(
                "windows_batch_size",
                [256, 512, 1024],
            )
        ),
    }


def objective_autoformer(
        trial,
        realizations,
        autoformer_parameters,
):
    """
    Objective function for Autoformer tuning.

    Returns
    -------
    float
        Mean validation RMSE across the selected realizations.
    """

    params = autoformer_parameters.copy()

    params.update(
        sample_autoformer_params(
            trial=trial,
        )
    )

    rmse_values = []

    for realization in realizations:

        forecaster = None

        try:
            forecaster = AutoformerForecaster(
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


def tune_autoformer(
    sequences_dict,
    n_trials=20,
    num_realizations=1,
    h=24,
    input_size=24,
    learning_rate=0.001,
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
    inference_windows_batch_size=512,
    scaler_type="identity",
    loss="mse",
    activation="relu",
    num_lr_decays=-1,
    verbose=0,
    enable_progress_bar=False,
    random_seed=42,
):
    """
    Tune Autoformer hyperparameters for each aggregation level.

    The first ``num_realizations`` realizations of each aggregation level are
    used during tuning. Each trial uses the full training split of each
    selected realization and minimizes their mean validation RMSE.

    Parameters
    ----------
    sequences_dict : dict
        Dictionary containing realizations for each aggregation level.

    n_trials : int, default=20
        Number of Optuna trials per aggregation level.

    num_realizations : int, default=1
        Number of realizations used to evaluate each Optuna trial.

    h : int, default=24
        Forecast horizon.

    input_size : int, default=24
        Number of historical timesteps used as model input.

    learning_rate : float, default=0.001
        Learning rate used during model training.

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

    max_steps : int, default=500
        Maximum number of training steps per trial.

    early_stop_patience_steps : int, default=5
        Number of validation checks without improvement before
        early stopping.

    val_check_steps : int, default=50
        Number of training steps between validation checks.

    batch_size : int, default=32
        Training batch size.

    valid_batch_size : int or None, default=None
        Validation batch size.

    inference_windows_batch_size : int, default=512
        Number of inference windows processed per batch.

    scaler_type : str, default="identity"
        Internal NeuralForecast scaling method.

    loss : str, default="mse"
        Training loss.

    activation : str, default="gelu"
        Autoformer activation function.

    num_lr_decays : int, default=-1
        Number of scheduled learning-rate reductions.

    verbose : int, default=0
        NeuralForecast verbosity.

    enable_progress_bar : bool, default=False
        Whether to display the training progress bar.

    random_seed : int, default=42
        Seed used by Optuna and Autoformer.

    Returns
    -------
    tuple
        Best parameter dictionary and tuning information.

        best_params_dict : dict
            Complete best Autoformer parameter dictionary for each
            aggregation level.

        time_dict : dict
            Energy consumed and total time spent during tuning.
    """

    tracker = EmissionsTracker(
        save_to_file=False,
        log_level="error",
    )
    tracker.start()

    autoformer_parameters = {
        "h": h,
        "input_size": input_size,
        "learning_rate": learning_rate,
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
        "activation": activation,
        "num_lr_decays": num_lr_decays,
        "verbose": verbose,
        "enable_progress_bar": (
            enable_progress_bar
        ),
        "random_seed": random_seed,
    }

    best_params_dict = {}

    for aggregation_level, realizations in (
        sequences_dict.items()
    ):

        tuning_realizations = [
            realization.copy()
            for realization in realizations[:num_realizations]
        ]

        sampler = optuna.samplers.TPESampler(
            seed=random_seed,
            n_startup_trials=max(int(n_trials / 4), 3))

        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
            study_name=(
                f"autoformer_{aggregation_level}"
            ),
        )

        study.optimize(
            lambda trial: objective_autoformer(
                trial=trial,
                realizations=tuning_realizations,
                autoformer_parameters=autoformer_parameters,
            ),
            n_trials=n_trials,
            gc_after_trial=True,
            show_progress_bar=False,
        )

        best_params = (
            autoformer_parameters.copy()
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
    time_dict = {"energy_consumed": round(tracker.final_emissions_data.energy_consumed * 1000, 8),
                 "time_spent": round(tracker.final_emissions_data.duration, 8),
                 }
    return best_params_dict, time_dict
