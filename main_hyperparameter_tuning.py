"""Tune and save parameters for selected benchmark models."""

from pprint import pprint

from train_models import (
    build_forecasting_data,
    get_or_tune_parameters,
    model_configs,
    parameter_options,
)


# Model names must have an active entry in model_configs.
datasets_to_tune = [

 #    "public",
     "work",
]

models_to_tune = [
    #"LSTM",
    # "TCN",
    # "GRU",
    # "CatBoost",
    "XGBoost",
   # "TiDE",
    # "NHITS",
    # "TFT",
    # "Autoformer",
    # "Chronos2",
  #  "DLinear",
    # "NLinear",
]


def main():
    forecasting_data = build_forecasting_data()
    tuning_results = {}
    for dataset_tag, dataset_data in forecasting_data.items():
        if dataset_tag not in datasets_to_tune:
            continue

        tuning_results[dataset_tag] = {}
        for model_tag, config in model_configs.items():
            if model_tag not in models_to_tune or config["tuning_function"] is None:
                continue

            input_data = dataset_data[config["input_type"]]
            print(
                f"Tuning {model_tag} on {dataset_tag} "
                f"| aggregations={list(input_data)} "
                f"| trials={config['n_trials']} "
                f"| realizations={config['num_realizations']}"
            )
            parameters, tuning_info = get_or_tune_parameters(
                input_data=input_data,
                dataset_tag=dataset_tag,
                model_tag=model_tag,
                tune=True,
                **parameter_options(dataset_tag, model_tag, config),
            )
            tuning_results[dataset_tag][model_tag] = {
                "parameters": parameters,
                "tuning_info": tuning_info,
            }

    pprint(tuning_results)


if __name__ == "__main__":
    main()
