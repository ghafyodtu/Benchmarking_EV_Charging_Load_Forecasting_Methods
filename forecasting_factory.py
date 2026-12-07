from aggregation_creation import extract_realization
import tensorflow as tf
import json
from pathlib import Path
import torch
import gc


def run_forecasting_pipeline(
        sequences_dict,
        forecaster_class,
        forecaster_kwargs,
        continuous_dict=None,
        n_models_per_realization=1,
        base_seed=42,
        save_model=False,
):
    """
    Train and evaluate forecasting models for all aggregation levels and
    realizations.

    The pipeline supports both sequence-based and continuous-data
    forecasters.

    Sequence-based forecasters, such as LSTM and TCN, receive realizations
    from ``sequences_dict``. These realizations contain pre-generated input
    sequences and target arrays.

    Continuous-data forecasters, such as PatchTST and iTransformer, receive
    realizations from ``continuous_dict``. These realizations contain
    chronological train, validation, and test DataFrames.

    When ``continuous_dict`` is provided, it becomes the input source for the
    pipeline. Otherwise, ``sequences_dict`` is used.

    For each aggregation level and realization, one or more independently
    initialized models are trained. A new forecaster instance is created for
    every model, and each model receives a different random seed.

    Parameters
    ----------
    sequences_dict : dict
        Dictionary containing pre-generated sequence data for sequence-based
        forecasters.

        Expected structure::

            {
                aggregation_level: [
                    {
                        "train": {
                            "X": ndarray,
                            "y": ndarray,
                            "origin_timestamps": ndarray,
                            "feature_columns": list,
                            ...
                        },
                        "validation": {
                            "X": ndarray,
                            "y": ndarray,
                            ...
                        },
                        "test": {
                            "X": ndarray,
                            "y": ndarray,
                            ...
                        },
                    },
                    ...
                ]
            }

        This dictionary is used when ``continuous_dict`` is ``None``.

    forecaster_class : type
        Forecasting class implementing the ``BaseForecaster`` interface.

        The class must accept the parameters stored in
        ``forecaster_kwargs`` and provide a ``run(realization)`` method.

        Examples include:

        - ``LSTMForecaster``
        - ``TCNForecaster``
        - ``PatchTSTForecaster``
        - ``ITransformerForecaster``

    forecaster_kwargs : dict
        Complete forecaster parameter dictionary for each aggregation level.

        Expected structure::

            {
                aggregation_level: {
                    "parameter_name": value,
                    ...
                },
                ...
            }

        The parameter dictionary for the current aggregation level is copied
        before each model is created. Its ``random_seed`` value is then
        replaced by the seed assigned to the current model.

    continuous_dict : dict or None, default=None
        Dictionary containing continuous chronological data for forecasters
        that do not use pre-generated sequence arrays.

        Expected structure::

            {
                aggregation_level: [
                    {
                        "train": train_dataframe,
                        "validation": validation_dataframe,
                        "test": test_dataframe,
                    },
                    ...
                ]
            }

        When provided, this dictionary is used instead of
        ``sequences_dict`` for aggregation and realization iteration.

        This input is intended for models such as PatchTST and iTransformer,
        which construct their own temporal windows internally.

    n_models_per_realization : int, default=3
        Number of independently initialized models trained for each
        realization.

        Training multiple models allows the variability caused by random
        initialization to be measured.

    base_seed : int, default=42
        Starting seed used to generate the model seeds.

        For each realization and model, the seed is calculated as::

            base_seed
            + realization_index * n_models_per_realization
            + model_index
    save_model : bool
        saves the model if True.


    Returns
    -------
    dict
        Nested dictionary containing the results for every aggregation level,
        realization, and independently initialized model.

        Structure::

            {
                aggregation_level: [

                    # realization 0
                    [
                        {
                            "model": object,
                            "training_history": dict,
                            "validation": {
                                "metrics": dict,
                            },
                            "test": {
                                "metrics": dict,
                            },
                            "seed": int,
                            "model_index": int,
                            "energy_consumed": float,
                            "time_spent": float,
                            "forcaster_model_type": str,
                        },
                        ...
                    ],

                    # realization 1
                    [
                        ...
                    ],

                    ...
                ]
            }

    Notes
    -----
    - Every model is created and trained from scratch.
    - A separate forecaster instance is created for every random seed.
    - The parameters may differ between aggregation levels.
    - The CodeCarbon tracker measures training duration and energy
      consumption for every trained model.
    - TensorFlow backend state is cleared only when the returned model is a
      ``tf.keras.Model``.
    - When ``continuous_dict`` is provided, ``sequences_dict`` is not used
      for realization extraction.
    - The forecaster's ``run()`` method must return at least ``model``,
      ``training_history``, ``validation``, and ``test``.
    """
    if continuous_dict:
        input_dict = continuous_dict
    else:
        input_dict = sequences_dict
    results_dict = {}

    for aggregation_level, realizations in input_dict.items():

        print(f"\nAggregation level: {aggregation_level}")

        aggregation_results = []

        for realization_index in range(len(realizations)):

            print(
                f"\nRealization "
                f"{realization_index + 1}/{len(realizations)}"
            )

            if continuous_dict:
                realization = continuous_dict[
                    aggregation_level
                ][
                    realization_index
                ]
            else:
                realization = extract_realization(
                    sequences_dict=sequences_dict,
                    aggregation_level=aggregation_level,
                    realization_index=realization_index,
                )

            realization_results = []

            for model_index in range(n_models_per_realization):

                seed = (
                        base_seed
                        + realization_index * n_models_per_realization
                        + model_index
                )

                print(
                    f"Model {model_index + 1}/"
                    f"{n_models_per_realization}, seed={seed}"
                )

                model_kwargs = forecaster_kwargs[aggregation_level].copy()
                model_kwargs["random_seed"] = seed

                forecaster = forecaster_class(
                    **model_kwargs
                )

                forecast_result = forecaster.run(
                    realization
                )

                forecast_result["seed"] = seed
                forecast_result["model_index"] = model_index
                forecast_result["forecaster_model_type"] = str(forecaster.model_name_)
                realization_results.append(
                    forecast_result
                )
                if not save_model:
                    forecast_result["model"] = None
                if isinstance(forecast_result.get("model"), tf.keras.Model):
                    tf.keras.backend.clear_session()

                gc.collect()
                del forecaster
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            aggregation_results.append(
                realization_results
            )

        results_dict[aggregation_level] = (
            aggregation_results
        )
    return results_dict


def load_forecast_results(
        file_path="forecast_results.json",
):
    file_path = Path(file_path)

    if not file_path.exists():
        return {}

    with open(file_path, "r") as file:
        return json.load(file)


def save_forecast_results(
        results,
        file_path="forecast_results.json",
):
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w") as file:
        json.dump(
            results,
            file,
            indent=4,
        )
