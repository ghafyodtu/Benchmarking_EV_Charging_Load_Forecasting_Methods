import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)
import numpy as np
import random
import importlib
import tensorflow as tf
import os
import logging
from pathlib import Path
# Set random seeds
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)
import functions_ev_data
importlib.reload(functions_ev_data)
from functions_ev_data import load_other_ev_data


import forecasting_factory
importlib.reload(forecasting_factory)
from forecasting_factory import (
    run_forecasting_pipeline,
    save_forecast_results,
    load_forecast_results,
)


import aggregation_creation
importlib.reload(aggregation_creation)
from aggregation_creation import prepare_forecasting_data

import forecasters
importlib.reload(forecasters)
from forecasters import (
    LSTMForecaster,
    TCNForecaster,
    GRUForecaster,
    BaseForecaster,
)


import transformermodels
importlib.reload(transformermodels)
from transformermodels import TFTForecaster, AutoformerForecaster


import hyperparameter_tuning
importlib.reload(hyperparameter_tuning)
from hyperparameter_tuning import tune_lstm, tune_tcn, tune_gru, tune_catboost, tune_xgboost, get_or_tune_parameters



import transfomer_models_hyperparameters
importlib.reload(transfomer_models_hyperparameters)
from transfomer_models_hyperparameters import tune_autoformer, tune_tft



import mlp_models_hyperparameters
importlib.reload(mlp_models_hyperparameters)
from mlp_models_hyperparameters import tune_tide, tune_nhits


import mlp_models
importlib.reload(mlp_models)
from mlp_models import TiDEForecaster, NHITSForecaster

from Boosting_methods import CatBoostForecaster, XGBoostForecaster


import foundation_models
importlib.reload(foundation_models)
from foundation_models import Chronos2Forecaster

import linear_models
importlib.reload(linear_models)
from linear_models import DLinearForecaster, NLinearForecaster


import linear_models_hyperparameters
importlib.reload(linear_models_hyperparameters)
from linear_models_hyperparameters import tune_dlinear, tune_nlinear


# --------------------------------------------------
# Suppress warnings / logs
# --------------------------------------------------

# TensorFlow C++ logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# Python warnings
warnings.filterwarnings("ignore")

# TensorFlow Python logger
logging.getLogger("tensorflow").setLevel(logging.ERROR)

# PyTorch Lightning logs
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)


model_configs = {
    # "LSTM": {
    #     "forecaster_class": LSTMForecaster,
    #     "tuning_function": tune_lstm,
    #     "input_type": "sequences",
    #     "n_trials": 20,
    #     "num_realizations": 3,
    # },
    # "GRU": {
    #     "forecaster_class": GRUForecaster,
    #     "tuning_function": tune_gru,
    #     "input_type": "sequences",
    #     "n_trials": 20,
    #     "num_realizations": 3,
    # },
    # "TCN": {
    #     "forecaster_class": TCNForecaster,
    #     "tuning_function": tune_tcn,
    #     "input_type": "sequences",
    #     "n_trials": 20,
    #     "num_realizations": 3,
    # },
    # "CatBoost": {
    #     "forecaster_class": CatBoostForecaster,
    #     "tuning_function": tune_catboost,
    #     "input_type": "sequences",
    #     "n_trials": 20,
    #     "num_realizations": 3,
    # },
    "XGBoost": {
        "forecaster_class": XGBoostForecaster,
        "tuning_function": tune_xgboost,
        "input_type": "sequences",
        "n_trials": 20,
        "num_realizations": 3,
    },
    # "TFT": {
    #     "forecaster_class": TFTForecaster,
    #     "tuning_function": tune_tft,
    #     "input_type": "dataframes",
    #     "n_trials": 20,
    #     "num_realizations": 3,
    # },
    # "Autoformer": {
    #     "forecaster_class": AutoformerForecaster,
    #     "tuning_function": tune_autoformer,
    #     "input_type": "dataframes",
    #     "n_trials": 20,
    #     "num_realizations": 3,
    # },
    # "TiDE": {
    #     "forecaster_class": TiDEForecaster,
    #     "tuning_function": tune_tide,
    #     "input_type": "dataframes",
    #     "n_trials": 20,
    #     "num_realizations": 3,
    # },
    # "NHITS": {
    #     "forecaster_class": NHITSForecaster,
    #     "tuning_function": tune_nhits,
    #     "input_type": "dataframes",
    #     "n_trials": 20,
    #     "num_realizations": 3,
    # },
    # "Chronos2": {
    #     "forecaster_class": Chronos2Forecaster,
    #     "tuning_function": None,
    #     "input_type": "dataframes",
    #     "n_trials": 20,
    #     "num_realizations": 3,
    #
    # },
    # "DLinear": {
    # "forecaster_class": DLinearForecaster,
    # "tuning_function": tune_dlinear,
    # "input_type": "dataframes",
    # "n_trials": 20,
    # "num_realizations": 3,
    # },
    # #
    # "NLinear": {
    #     "forecaster_class": NLinearForecaster,
    #     "tuning_function": tune_nlinear,
    #     "input_type": "dataframes",
    #     "n_trials": 20,
    #     "num_realizations": 3,
    # },

}


future_features = {
    "residential": [
        "weekday",
        "hour_sin",
        "hour_cos",
        "temperature_2m_c",
        "rain_mm",
        "wind_speed_10m_km_h",
        "price",
    ],
    "public": [
        "weekday",
        "hour_sin",
        "hour_cos",
        "temperature_2m_c",
        "rain_mm",
        "wind_speed_10m_km_h",
        "price",
    ],
    "work": [
        "weekday",
        "hour_sin",
        "hour_cos",
        "temperature_2m_c",
        "rain_mm",
        "wind_speed_10m_km_h",
    ],
}

future_exog_models = {
    "TiDE",
    "NHITS",
    "TFT",
    "Autoformer",
    "DLinear",
    "NLinear",
}


# Select datasets and models to forecast.
# Model names must have an active entry in model_configs.
datasets_to_run = [
    # "residential",
    # "public",
     "work",
]

models_to_run = [
    # "LSTM",
    # "TCN",
    # "GRU",
    # "CatBoost",
     "XGBoost",
    # "TiDE",
    # "NHITS",
    # "TFT",
    # "Autoformer",
    # "Chronos2",
    # "DLinear",
    # "NLinear",
]


def build_forecasting_data(*, aggregation_levels=None, realization_counts=None):
    cbid_ts_dict_c, weather_df_c, price_df_c = load_other_ev_data(
        file_path="data_sets/EV_data/chinese_public_data_stations.parquet",
        cbid_col="CBID",
        timestamp_col="timestamp",
        start_date="2022-09-1",
        end_date="2023-02-25"
    )

    cbid_ts_dict_du, weather_df_du, price_df_du = load_other_ev_data(
        file_path="data_sets/EV_data/dutch_data/dutch_data_stations.parquet",
        cbid_col="CBID",
        timestamp_col="timestamp",
        start_date="2023-09-1",
        end_date="2024-02-25"
    )

    data_config = {
        "raw_data_list": [

            cbid_ts_dict_c,
            cbid_ts_dict_du,
        ],
        "weather_data_list": [

            weather_df_c,
            weather_df_du,
        ],
        "price_data_list": [

            price_df_c,
            price_df_du,
        ],
        "dataset_tags": [

            "public",
            "work",
        ],
        "aggregation_levels": {

            "public": [15, 30, 45, 60, 75, 90],
            "work": [15, 30, 45, 60, 75, 90],
        },

        "realization_counts": {

            "public": [18, 9, 6, 5, 4, 3],
            "work": [18, 9, 6, 5, 4, 3],
        },
        "history_length": 24,
        "forecast_origin": 13,
        "forecast_horizon": 24,
        "signal_column": "energy",
        "train_fraction": 0.65,
        "validation_fraction": 0.17,
        "make_average": True,
        "drop_columns": ["is_holiday", "cloud_cover"],
        "excluded_columns": [
            "is_holiday",
            "weekday",
        ],
    }
    if aggregation_levels is not None:
        data_config["aggregation_levels"] = aggregation_levels
    if realization_counts is not None:
        data_config["realization_counts"] = realization_counts

    return prepare_forecasting_data(**data_config)


def parameter_options(dataset_tag, model_tag, config):
    options = {
        "tuning_function": config["tuning_function"],
        "n_trials": config["n_trials"],
        "num_realizations": config["num_realizations"],
    }
    if model_tag in future_exog_models:
        options["futr_exog_list"] = future_features[dataset_tag]
    return options


def fixed_parameters(dataset_tag, model_tag, input_data):
    if model_tag == "Chronos2":
        return {
            aggregation_level: {
                "h": 24,
                "signal_column": "energy",
                "timestamp_column": "timestamp",
                "freq": "h",
                "known_covariates_names": (
                    future_features[
                        dataset_tag
                    ]
                ),
                "model_path": (
                    "autogluon/chronos-2"
                ),
                "batch_size": 32,
                "prediction_step_size": 24,
                "predictor_path": None,
                "device": None,
                "verbose": 0,
                "random_seed": 42,
            }
            for aggregation_level
            in input_data.keys()
        }
    return None


def main():
    forecasting_data = {
        tag: data
        for tag, data in build_forecasting_data().items()
        if tag in datasets_to_run
    }
    selected_model_configs = {
        tag: config for tag, config in model_configs.items() if tag in models_to_run
    }

    model_parameters = {}
    for dataset_tag, dataset_data in forecasting_data.items():
        model_parameters[dataset_tag] = {}
        for model_tag, config in selected_model_configs.items():
            input_data = dataset_data[config["input_type"]]
            if config["tuning_function"] is None:
                parameters = fixed_parameters(dataset_tag, model_tag, input_data)
            else:
                print(f"Loading stored parameters for {dataset_tag} - {model_tag}")
                parameters, _ = get_or_tune_parameters(
                    input_data=input_data,
                    dataset_tag=dataset_tag,
                    model_tag=model_tag,
                    tune=False,
                    **parameter_options(dataset_tag, model_tag, config),
                )
            model_parameters[dataset_tag][model_tag] = parameters

    for dataset_tag, dataset_data in forecasting_data.items():
        for model_tag, config in selected_model_configs.items():
            print(
                f"\nForecasting: "
                f"{dataset_tag} - {model_tag}"
            )

            forecaster_class = config[
                "forecaster_class"
            ]

            parameters_dict = model_parameters[
                dataset_tag
            ][model_tag]

            # ----------------------------------------------
            # Select input type
            # ----------------------------------------------

            if config["input_type"] == "sequences":

                sequences_input = dataset_data[
                    "sequences"
                ]

                continuous_input = None

            else:

                sequences_input = None

                continuous_input = dataset_data[
                    "dataframes"
                ]

            # ----------------------------------------------
            # Run forecasting
            # ----------------------------------------------

            model_results = run_forecasting_pipeline(
                sequences_dict=sequences_input,
                continuous_dict=continuous_input,
                forecaster_class=forecaster_class,
                forecaster_kwargs=parameters_dict,
                n_models_per_realization=config.get(
                    "n_models_per_realization",
                    1 if model_tag == "Chronos2" else 3,
                ),
                base_seed=config.get(
                    "base_seed",
                    42,
                ),
            )


            # ----------------------------------------------
            # Persistent results - one file per model
            # ----------------------------------------------

            model_file = (
                    Path("results")
                    / f"forecasting_results_{model_tag}.json"
            )

            stored_model_results = load_forecast_results(
                model_file
            )

            stored_model_results[
                dataset_tag
            ] = model_results

            save_forecast_results(
                stored_model_results,
                model_file,
            )

            print(
                f"Saved {dataset_tag} - {model_tag} "
                f"to {model_file}."
            )


if __name__ == "__main__":
    main()
