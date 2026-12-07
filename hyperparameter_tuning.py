from forecasters import LSTMForecaster
from forecasters import TCNForecaster, GRUForecaster
import tensorflow as tf
import optuna
import gc
from codecarbon import EmissionsTracker
import ast
from pathlib import Path
from pprint import pformat
import numpy as np
import torch
from Boosting_methods import XGBoostForecaster, CatBoostForecaster


def sample_lstm_params(trial):

    return {
        "lstm_units": trial.suggest_categorical(
            "lstm_units",
            [32, 64, 128],
        ),

        "lstm_layers": trial.suggest_categorical(
            "lstm_layers",
            [1, 2],
        ),

        "dense_units": trial.suggest_categorical(
            "dense_units",
            [16, 32, 64],
        ),

        "dropout_rate": trial.suggest_float(
            "dropout_rate",
            0.05,
            0.25,
            step=0.05,
        ),

        "batch_size": trial.suggest_categorical(
            "batch_size",
            [16, 32, 64],
        ),
    }


def objective_lstm(
    trial,
    realizations,
    lstm_parameters,
):
    """
    Objective function for LSTM hyperparameter tuning.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Current Optuna trial.
    realizations : list of dicts
        Realizations used to evaluate each hyperparameter trial.
    lstm_parameters : dict
        Default LSTM parameters.

    Returns
    -------
    float
        Validation RMSE.
    """
    params = lstm_parameters.copy()
    params.update(
        sample_lstm_params(trial)
    )

    rmse_values = []

    for realization in realizations:

        forecaster = LSTMForecaster(
            **params
        )

        results = forecaster.run_validation(
            realization
        )

        rmse_values.append(
            results["validation"]["metrics"]["rmse"]
        )

        tf.keras.backend.clear_session()

    return np.mean(rmse_values)


def tune_lstm(
    sequences_dict,
    n_trials=50,
    num_realizations=1,
    learning_rate=0.001,
    loss="mse",
    epochs=100,
    patience=20,
    verbose=0,
    shuffle=True,
    random_seed=42,
):
    """
    Tune LSTM hyperparameters for each aggregation level.

    Parameters
    ----------
    sequences_dict : dict
        Output from create_sequences().
    n_trials : int, default=50
        Number of Optuna trials.
    num_realizations : int, default=1
        Number of realizations to tune the hyperparameters.
    learning_rate : float, default=0.001
    loss : str, default="mse"
    epochs : int, default=30
    patience : int, default=5
    verbose : int, default=0
    shuffle : bool, default=True
    random_seed : int, default=42

    Returns
    -------
    dict
        Best parameter dictionary for each aggregation level.
    """
    tracker = EmissionsTracker(
        save_to_file=False,
        log_level="critical",
    )
    tracker.start()

    lstm_parameters = {
        "learning_rate": learning_rate,
        "loss": loss,
        "epochs": epochs,
        "patience": patience,
        "verbose": verbose,
        "shuffle": shuffle,
        "random_seed": random_seed,
    }

    best_params_dict = {}

    if num_realizations < 1:
        raise ValueError(
            "num_realization must be at least 1."
        )

    for aggregation_level, realizations in sequences_dict.items():

        tuning_realizations = realizations[:min(num_realizations, len(realizations))]

        sampler = optuna.samplers.TPESampler(
            seed=random_seed,
            n_startup_trials=max(int(n_trials/4), 1),
        )

        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
        )

        study.optimize(
            lambda trial: objective_lstm(
                trial=trial,
                realizations=tuning_realizations,
                lstm_parameters=lstm_parameters,
            ),
            n_trials=n_trials,
        )

        best_params = lstm_parameters.copy()
        best_params.update(
            study.best_params
        )

        best_params_dict[
            aggregation_level
        ] = best_params

        tf.keras.backend.clear_session()

    tracker.stop()

    time_dict = {
        "energy_consumed": round(tracker.final_emissions_data.energy_consumed * 1000, 8,),
        "time_spent": round(tracker.final_emissions_data.duration, 8,),
    }
    return best_params_dict, time_dict


def sample_tcn_params(trial):
    """
    Sample TCN hyperparameters for an Optuna trial.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Current Optuna trial.

    Returns
    -------
    dict
        Sampled TCN hyperparameters.
    """

    dilation_options = {
        "short": (1, 2),
        "medium": (1, 2, 4),
        "long": (1, 2, 4, 8),
        "very_long": (1, 2, 4, 8, 16),
    }

    dilation_name = trial.suggest_categorical(
        "dilation_name",
        list(dilation_options.keys()),
    )

    return {
        "nb_filters": trial.suggest_categorical(
            "nb_filters",
            [32, 64, 128],
        ),
        "dense_units": trial.suggest_categorical(
            "dense_units",
            [16, 24, 32, 64],
        ),
        "kernel_size": trial.suggest_categorical(
            "kernel_size",
            [2, 3, 5],
        ),
        "nb_stacks": trial.suggest_categorical(
            "nb_stacks",
            [1, 2, 3],
        ),
        "dilations": dilation_options[dilation_name],
        "dropout_rate": trial.suggest_float(
            "dropout_rate",
            0.05,
            0.25,
            step=0.05,
        ),
        "batch_size": trial.suggest_categorical(
            "batch_size",
            [16, 32, 64],
        ),
    }


def objective_tcn(
        trial,
        realizations,
        tcn_parameters,
):
    """
    Objective function for TCN hyperparameter tuning.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Current Optuna trial.

    realizations : list of dicts
        Realizations used to evaluate each hyperparameter trial.

    tcn_parameters : dict
        Fixed TCN parameters.

    Returns
    -------
    float
        Validation RMSE.
    """

    params = tcn_parameters.copy()
    params.update(sample_tcn_params(trial))

    rmse_values = []

    for realization in realizations:

        forecaster = TCNForecaster(
            **params
        )

        results = forecaster.run_validation(
            realization
        )

        rmse_values.append(
            results["validation"]["metrics"]["rmse"]
        )

        tf.keras.backend.clear_session()

    return np.mean(rmse_values)


def tune_tcn(
        sequences_dict,
        n_trials=20,
        num_realizations=1,
        learning_rate=0.001,
        loss="mse",
        epochs=100,
        patience=20,
        verbose=0,
        shuffle=True,
        random_seed=42,
):
    """
    Tune TCN hyperparameters for every aggregation level.

    Only the first realization of each aggregation level is used during
    tuning. The returned dictionary contains a complete TCN parameter
    configuration for each aggregation level.

    Parameters
    ----------
    sequences_dict : dict
        Main sequence dictionary.

    n_trials : int, default=50
        Number of Optuna trials for each aggregation level.

    num_realizations : int, default=1
        The first ``num_realization`` realizations of each aggregation level are
        used during tuning. Each Optuna trial is evaluated on all selected
        realizations, and their mean validation RMSE is minimized.

    learning_rate : float, default=0.001
        Fixed learning rate.

    loss : str, default="mse"
        Fixed training loss.

    epochs : int, default=30
        Maximum number of training epochs.

    patience : int or None, default=5
        Early-stopping patience.

    verbose : int, default=0
        TensorFlow training verbosity.

    shuffle : bool, default=True
        Whether training samples are shuffled before each epoch.

    random_seed : int, default=42
        Seed used by Optuna and the TCN forecaster.

    Returns
    -------
    dict
        Complete best-parameter dictionary for each aggregation level.
    """
    tracker = EmissionsTracker(
        save_to_file=False,
        log_level="critical",
    )
    tracker.start()

    tcn_parameters = {
        "learning_rate": learning_rate,
        "loss": loss,
        "epochs": epochs,
        "patience": patience,
        "verbose": verbose,
        "shuffle": shuffle,
        "random_seed": random_seed,
    }

    best_params_dict = {}

    for aggregation_level, realizations in sequences_dict.items():

        tuning_realizations = realizations[:min(num_realizations, len(realizations))]

        sampler = optuna.samplers.TPESampler(
            seed=random_seed,
            n_startup_trials=max(int(n_trials/4), 1),
        )

        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
        )

        study.optimize(
            lambda trial: objective_tcn(
                trial=trial,
                realizations=tuning_realizations,
                tcn_parameters=tcn_parameters,
            ),
            n_trials=n_trials,
        )

        best_params = tcn_parameters.copy()

        best_trial_params = study.best_params.copy()
        dilation_name = best_trial_params.pop(
            "dilation_name"
        )

        dilation_options = {
            "short": (1, 2),
            "medium": (1, 2, 4),
            "long": (1, 2, 4, 8),
            "very_long": (1, 2, 4, 8, 16),
        }

        best_trial_params["dilations"] = (
            dilation_options[dilation_name]
        )

        best_params.update(best_trial_params)

        best_params_dict[aggregation_level] = (
            best_params
        )

        tf.keras.backend.clear_session()

    tracker.stop()
    time_dict = {"energy_consumed": round(tracker.final_emissions_data.energy_consumed * 1000, 8),
                 "time_spent": round(tracker.final_emissions_data.duration, 8),
                 }
    return best_params_dict, time_dict


def sample_gru_params(trial):
    """
    Sample GRU hyperparameters for an Optuna trial.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Current Optuna trial.

    Returns
    -------
    dict
        Sampled GRU hyperparameters.
    """


    return {
        "gru_units": trial.suggest_categorical(
            "gru_units",
            [32, 64, 128],
        ),

        "gru_layers": trial.suggest_categorical(
            "gru_layers",
            [1, 2],
        ),

        "dense_units": trial.suggest_categorical(
            "dense_units",
            [16, 32, 64],
        ),

        "dropout_rate": trial.suggest_float(
            "dropout_rate",
            0.05,
            0.25,
            step=0.05,
        ),

        "batch_size": trial.suggest_categorical(
            "batch_size",
            [16, 32, 64],
        ),
    }


def objective_gru(
        trial,
        realizations,
        gru_parameters,
):
    """
    Objective function for GRU hyperparameter tuning.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Current Optuna trial.

    realizations : list of dicts
        Realizations used to evaluate each hyperparameter trial.

    gru_parameters : dict
        Fixed GRU parameters.

    Returns
    -------
    float
        Mean validation RMSE across the selected realizations.
    """

    params = gru_parameters.copy()
    params.update(
        sample_gru_params(trial)
    )

    rmse_values = []

    for realization in realizations:

        forecaster = GRUForecaster(
            **params
        )

        results = forecaster.run_validation(
            realization
        )

        rmse_values.append(
            results["validation"]["metrics"]["rmse"]
        )

        tf.keras.backend.clear_session()

    return np.mean(rmse_values)


def tune_gru(
    sequences_dict,
    n_trials=50,
    num_realizations=1,
    learning_rate=0.001,
    loss="mse",
    epochs=100,
    patience=20,
    verbose=0,
    shuffle=True,
    random_seed=42,
):
    """
    Tune GRU hyperparameters for each aggregation level.


    Parameters
    ----------
    sequences_dict : dict
        Output from ``create_sequences()``.

    n_trials : int, default=50
        Number of Optuna trials for each aggregation level.

    num_realizations : int, default=1
        The first ``num_realization`` realizations of each aggregation level are
        used during tuning. Each Optuna trial is evaluated on all selected
        realizations, and their mean validation RMSE is minimized.

    learning_rate : float, default=0.001
        Fixed learning rate.

    loss : str, default="mse"
        Fixed training loss.

    epochs : int, default=30
        Maximum number of training epochs.

    patience : int or None, default=5
        Early-stopping patience.

    verbose : int, default=0
        TensorFlow training verbosity.

    shuffle : bool, default=True
        Whether training samples are shuffled before each epoch.

    random_seed : int, default=42
        Seed used by Optuna and the GRU forecaster.

    Returns
    -------
    dict
        Complete best-parameter dictionary for each aggregation level.
    """
    tracker = EmissionsTracker(
        save_to_file=False,
        log_level="critical",
    )
    tracker.start()
    gru_parameters = {
        "learning_rate": learning_rate,
        "loss": loss,
        "epochs": epochs,
        "patience": patience,
        "verbose": verbose,
        "shuffle": shuffle,
        "random_seed": random_seed,
    }

    best_params_dict = {}

    for aggregation_level, realizations in sequences_dict.items():

        tuning_realizations = realizations[
                              :min(num_realizations, len(realizations))
                              ]

        sampler = optuna.samplers.TPESampler(
            seed=random_seed,
            n_startup_trials=max(int(n_trials/4), 1),
        )

        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
        )

        study.optimize(
            lambda trial: objective_gru(
                trial=trial,
                realizations=tuning_realizations,
                gru_parameters=gru_parameters,
            ),
            n_trials=n_trials,
        )

        best_params = gru_parameters.copy()
        best_params.update(study.best_params)
        best_params_dict[aggregation_level] = best_params
        tf.keras.backend.clear_session()

    tracker.stop()
    time_dict = {"energy_consumed": round(tracker.final_emissions_data.energy_consumed * 1000, 8),
                 "time_spent": round(tracker.final_emissions_data.duration, 8),
                 }
    return best_params_dict, time_dict


def sample_catboost_params(trial):
    """
    Sample CatBoost hyperparameters for an Optuna trial.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Current Optuna trial.

    Returns
    -------
    dict
        Sampled CatBoost hyperparameters.
    """

    return {
        "depth": trial.suggest_int(
            "depth",
            4,
            10,
        ),
        "l2_leaf_reg": trial.suggest_float(
            "l2_leaf_reg",
            1.0,
            10.0,
        ),
        "random_strength": trial.suggest_float(
            "random_strength",
            0.0,
            2.0,
        ),
        "bagging_temperature": trial.suggest_float(
            "bagging_temperature",
            0.0,
            2.0,
        ),
    }


def objective_catboost(
        trial,
        realizations,
        catboost_parameters,
):
    """
    Objective function for CatBoost hyperparameter tuning.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Current Optuna trial.

    realizations : list of dicts
        Realizations used to evaluate each hyperparameter trial.

    catboost_parameters : dict
        Fixed CatBoost parameters.

    Returns
    -------
    float
        Mean validation RMSE across the selected realizations.
    """

    params = catboost_parameters.copy()
    params.update(
        sample_catboost_params(trial)
    )

    rmse_values = []

    for realization in realizations:

        forecaster = CatBoostForecaster(
            **params
        )

        results = forecaster.run_validation(
            realization
        )

        rmse_values.append(
            results["validation"]["metrics"]["rmse"]
        )

        del forecaster
        gc.collect()

    return np.mean(rmse_values)


def tune_catboost(
        sequences_dict,
        n_trials=30,
        num_realizations=1,
        iterations=500,
        learning_rate=0.02,
        loss="MultiRMSE",
        patience=100,
        verbose=0,
        bootstrap_type="Bayesian",
        task_type="CPU",
        random_seed=42,
):
    """
    Tune CatBoost hyperparameters for each aggregation level.

    The first ``num_realizations`` realizations of each aggregation level are
    used during hyperparameter tuning. Each Optuna trial is evaluated across
    all selected realizations, and their mean validation RMSE is minimized.

    Parameters
    ----------
    sequences_dict : dict
        Sequence dictionary produced by ``create_sequences()``.

    n_trials : int, default=50
        Number of Optuna trials for each aggregation level.

    num_realizations : int, default=1
        The first ``num_realization`` realizations of each aggregation level are
        used during tuning. Each Optuna trial is evaluated on all selected
        realizations, and their mean validation RMSE is minimized.

    iterations : int, default=500
        Maximum number of CatBoost boosting iterations.

    learning_rate : float, default=0.05
        Fixed CatBoost learning rate.

    loss : str, default="MultiRMSE"
        CatBoost loss function. ``MultiRMSE`` supports the multi-step
        target array.

    patience : int or None, default=50
        Number of iterations without validation improvement before
        early stopping.

    verbose : int, default=0
        CatBoost training verbosity.

    task_type : {"CPU", "GPU"}, default="CPU"
        Processing device used by CatBoost.

    bootstrap_type : {"Bayesian", "MVS", "Bernoulli", "No"}, default="Bayesian"
        Bootstrap sampling strategy used during training. Bayesian bootstrap
        enables tuning of ``bagging_temperature``. MVS is CatBoost's default
        sampling strategy for many CPU regression tasks.

    random_seed : int, default=42
        Seed used by both Optuna and CatBoost.

    Returns
    -------
    dict
        Complete best-parameter dictionary for every aggregation level.

        Structure::

            {
                aggregation_level: {
                    "iterations": ...,
                    "depth": ...,
                    "learning_rate": ...,
                    "l2_leaf_reg": ...,
                    "random_strength": ...,
                    "bagging_temperature": ...,
                    "loss": "MultiRMSE",
                    "patience": ...,
                    "verbose": ...,
                    "task_type": ...,
                    "random_seed": ...,
                },
                ...
            }
    """
    tracker = EmissionsTracker(
        save_to_file=False,
        log_level="critical",
    )
    tracker.start()
    catboost_parameters = {
        "iterations": iterations,
        "learning_rate": learning_rate,
        "loss": loss,
        "patience": patience,
        "verbose": verbose,
        "task_type": ("GPU" if torch.cuda.is_available()else "CPU"),
        "random_seed": random_seed,
        "bootstrap_type": bootstrap_type
    }

    best_params_dict = {}

    for aggregation_level, realizations in sequences_dict.items():

        tuning_realizations = realizations[
                              :min(num_realizations, len(realizations))
                              ]

        sampler = optuna.samplers.TPESampler(
            seed=random_seed,
            n_startup_trials=max(int(n_trials/4), 1),
        )

        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
        )

        study.optimize(
            lambda trial: objective_catboost(
                trial=trial,
                realizations=tuning_realizations,
                catboost_parameters=catboost_parameters,
            ),
            n_trials=n_trials,
        )

        best_params = catboost_parameters.copy()
        best_params.update(
            study.best_params
        )

        best_params_dict[
            aggregation_level
        ] = best_params

        gc.collect()

    tracker.stop()
    time_dict = {"energy_consumed": round(tracker.final_emissions_data.energy_consumed * 1000, 8),
                 "time_spent": round(tracker.final_emissions_data.duration, 8),
                 }
    return best_params_dict, time_dict


def sample_xgboost_params(trial):
    """
    Sample XGBoost hyperparameters for an Optuna trial.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Current Optuna trial.

    Returns
    -------
    dict
        Sampled XGBoost hyperparameters.
    """

    return {
        "max_depth": trial.suggest_int(
            "max_depth",
            3,
            10,
        ),
        "min_child_weight": trial.suggest_float(
            "min_child_weight",
            1.0,
            10.0,
        ),
        "gamma": trial.suggest_float(
            "gamma",
            0.0,
            2.0,
        ),
        "subsample": trial.suggest_float(
            "subsample",
            0.6,
            1.0,
            step=0.1,
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree",
            0.6,
            1.0,
            step=0.1,
        ),
        "reg_alpha": trial.suggest_float(
            "reg_alpha",
            1e-8,
            10.0,
            log=True,
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda",
            1e-3,
            10.0,
            log=True,
        ),
    }


def objective_xgboost(
        trial,
        realizations,
        xgboost_parameters,
):
    """
    Objective function for XGBoost hyperparameter tuning.

    Parameters
    ----------
    trial : optuna.trial.Trial
        Current Optuna trial.

    realizations : list of dicts
        Realizations used to evaluate each hyperparameter trial.

    xgboost_parameters : dict
        Fixed XGBoost parameters.

    Returns
    -------
    float
        Mean validation RMSE across the selected realizations.
    """

    params = xgboost_parameters.copy()

    params.update(
        sample_xgboost_params(trial)
    )

    rmse_values = []

    for realization in realizations:

        forecaster = XGBoostForecaster(
            **params
        )

        results = forecaster.run_validation(
            realization
        )

        rmse_values.append(
            results["validation"]["metrics"]["rmse"]
        )

        del forecaster
        gc.collect()

    return np.mean(rmse_values)


def tune_xgboost(
        sequences_dict,
        n_trials=50,
        num_realizations=1,
        n_estimators=500,
        learning_rate=0.02,
        objective="reg:squarederror",
        eval_metric="rmse",
        multi_output_strategy="one_output_per_tree",
        tree_method="hist",
        device="cpu",
        patience=100,
        verbose=False,
        n_jobs=-1,
        random_seed=42,
):
    """
    Tune XGBoost hyperparameters for each aggregation level.


    Parameters
    ----------
    sequences_dict : dict
        Sequence dictionary produced by ``create_sequences()``.

    n_trials : int, default=50
        Number of Optuna trials for each aggregation level.

    num_realizations : int, default=1
        The first ``num_realization`` realizations of each aggregation level are
        used during tuning. Each Optuna trial is evaluated on all selected
        realizations, and their mean validation RMSE is minimized.

    n_estimators : int, default=1500
        Maximum number of boosting trees. Early stopping may stop training
        before this value is reached.

    learning_rate : float, default=0.03
        Fixed boosting learning rate.

    objective : str, default="reg:squarederror"
        XGBoost regression objective.

    eval_metric : str, default="rmse"
        Metric monitored during training and early stopping.

    multi_output_strategy : str, default="one_output_per_tree"
        Strategy used for multi-output regression.

    tree_method : str, default="hist"
        Tree construction algorithm.

    device : {"cpu", "cuda"}, default="cpu"
        Device used for model training.

    patience : int or None, default=100
        Number of boosting rounds without validation improvement before
        early stopping.

    verbose : bool, default=False
        Whether XGBoost prints evaluation progress.

    n_jobs : int, default=-1
        Number of CPU threads used during training.

    random_seed : int, default=42
        Seed used by both Optuna and XGBoost.

    Returns
    -------
    dict
        Complete best-parameter dictionary for each aggregation level.

        Structure::

            {
                aggregation_level: {
                    "n_estimators": ...,
                    "max_depth": ...,
                    "learning_rate": ...,
                    "min_child_weight": ...,
                    "gamma": ...,
                    "subsample": ...,
                    "colsample_bytree": ...,
                    "reg_alpha": ...,
                    "reg_lambda": ...,
                    "objective": ...,
                    "eval_metric": ...,
                    "multi_output_strategy": ...,
                    "tree_method": ...,
                    "device": ...,
                    "patience": ...,
                    "verbose": ...,
                    "n_jobs": ...,
                    "random_seed": ...,
                },
                ...
            }
    """
    tracker = EmissionsTracker(
        save_to_file=False,
        log_level="critical",
    )
    tracker.start()

    xgboost_parameters = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "objective": objective,
        "eval_metric": eval_metric,
        "multi_output_strategy": multi_output_strategy,
        "tree_method": tree_method,
        "device": ("gpu" if torch.cuda.is_available() else "cpu"),
        "patience": patience,
        "verbose": verbose,
        "n_jobs": n_jobs,
        "random_seed": random_seed,
    }

    best_params_dict = {}

    for aggregation_level, realizations in sequences_dict.items():

        tuning_realizations = realizations[
                              :min(num_realizations, len(realizations))
                              ]

        sampler = optuna.samplers.TPESampler(
            seed=random_seed,
            n_startup_trials=max(int(n_trials/4), 1),
        )

        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
        )

        study.optimize(
            lambda trial: objective_xgboost(
                trial=trial,
                realizations=tuning_realizations,
                xgboost_parameters=xgboost_parameters,
            ),
            n_trials=n_trials,
        )

        best_params = xgboost_parameters.copy()

        best_params.update(
            study.best_params
        )

        best_params_dict[
            aggregation_level
        ] = best_params

        gc.collect()

    tracker.stop()
    time_dict = {"energy_consumed": round(tracker.final_emissions_data.energy_consumed * 1000, 8),
                 "time_spent": round(tracker.final_emissions_data.duration, 8),
                 }
    return best_params_dict, time_dict


def load_tuning_results(file_path):
    """
    Load stored hyperparameter tuning results.

    Parameters
    ----------
    file_path : str or Path
        Path to the tuning-results text file.

    Returns
    -------
    dict
        Stored tuning results. An empty dictionary is returned if the
        file does not exist.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        return {}

    with open(file_path, "r") as file:
        content = file.read().strip()

    if not content:
        return {}

    return ast.literal_eval(content)


def save_tuning_results(
        tuning_results,
        file_path,
):
    """
    Save hyperparameter tuning results to a text file.
    """

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(file_path, "w") as file:
        file.write(
            pformat(
                tuning_results,
                sort_dicts=False,
                width=100,
            )
        )


def get_or_tune_parameters(
        input_data,
        dataset_tag,
        model_tag,
        tuning_function,
        tune=False,
        n_trials=50,
        num_realizations=1,
        file_path="hyperparameter_tuning_results.txt",
        save_file=True,
        **tuning_kwargs,
):
    """
    Either tune and overwrite parameters, or load the stored result.

    If ``tune=True``, hyperparameter tuning is always performed and the
    stored result for the selected dataset/model is replaced.

    If ``tune=False``, the existing stored result is returned without
    any validity checks.
    """

    tuning_results = load_tuning_results(
        file_path
    )

    # --------------------------------------------------
    # Load existing result
    # --------------------------------------------------

    if not tune:

        stored_result = (
            tuning_results
            .get(dataset_tag, {})
            .get(model_tag)
        )

        if stored_result is None:
            raise KeyError(
                f"No stored tuning result found for "
                f"{dataset_tag} - {model_tag}."
            )

        print(
            f"Loading existing {model_tag} parameters "
            f"for {dataset_tag}."
        )

        return (
            stored_result["parameters"],
            stored_result["tuning_info"],
        )

    # --------------------------------------------------
    # Tune explicitly
    # --------------------------------------------------

    print(
        f"Tuning {model_tag} for {dataset_tag} "
        f"| trials={n_trials} "
        f"| realizations={num_realizations}"
    )

    parameters_dict, tuning_info = (
        tuning_function(
            input_data,
            n_trials=n_trials,
            num_realizations=num_realizations,
            **tuning_kwargs,
        )
    )

    # --------------------------------------------------
    # Replace only this dataset/model in stored results
    # --------------------------------------------------

    tuning_results.setdefault(
        dataset_tag,
        {}
    )

    tuning_results[
        dataset_tag
    ][model_tag] = {
        "n_trials": n_trials,
        "aggregation_levels": sorted(
            input_data.keys()
        ),
        "parameters": parameters_dict,
        "tuning_info": tuning_info,
    }

    if save_file:
        save_tuning_results(
            tuning_results,
            file_path,
        )

    return parameters_dict, tuning_info
