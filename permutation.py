"""Run joint permutation importance and save the results for plotting."""

import argparse
import gc
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


PERMUTATION_RESULTS_FILE = "permutation_importance.csv"
MODELS_TO_RUN = ("LSTM", "XGBoost", "TiDE", "DLinear", "Chronos2")

SEQUENCE_MODELS = {
    "LSTM": "LSTMForecaster",
    "GRU": "GRUForecaster",
    "TCN": "TCNForecaster",
    "CatBoost": "CatBoostForecaster",
    "XGBoost": "XGBoostForecaster",
}

TRANSFORMER_MODELS = {
    "TFT": "TFTForecaster",
    "TiDE": "TiDEForecaster",
    "NHITS": "NHITSForecaster",
    "Autoformer": "AutoformerForecaster",
}

DARTS_MODELS = {
    "DLinear": "DLinearForecaster",
    "NLinear": "NLinearForecaster",
}

CHRONOS_MODELS = {"Chronos2": "Chronos2Forecaster"}


EXCLUDED_FEATURES = {
    "public": {"energy", "hour_sin", "hour_cos"},
    "work": {"energy", "weekday", "hour_sin", "hour_cos"},
}


class InsufficientPermutationData(ValueError):
    """The realization cannot produce a percentage change in RMSE."""


def train_forecaster(model_tag, forecaster_class, parameters, realization):
    """Build and fit the selected benchmark model with its saved parameters."""
    forecaster = forecaster_class(**{**parameters, "random_seed": 42})
    forecaster.build_model(realization)
    forecaster.fit(
        train_data=realization["train"],
        validation_data=None if model_tag in CHRONOS_MODELS else realization["validation"],
    )
    return forecaster


def rmse(y_true, y_pred):
    """Calculate RMSE for matching, finite target and prediction arrays."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape or not y_true.size:
        raise ValueError(f"Unexpected forecast shape {y_pred.shape} for targets {y_true.shape}.")
    value = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    if not np.isfinite(value):
        raise InsufficientPermutationData("RMSE is not finite.")
    return value


def evaluate_test_model(forecaster, realization):
    """Evaluate the fitted Keras or boosting model on its test sequences."""
    test = realization["test"]
    y_true = test["y"]
    return {
        "forecaster": forecaster,
        "test": test,
        "y_true": y_true,
        "rmse": rmse(y_true, forecaster.predict(test)),
        "feature_columns": list(test["feature_columns"]),
    }


def predict_transformer_window(forecaster, history, future):
    """Predict one horizon with NeuralForecast and its configured future covariates."""
    model = forecaster.model.models[0]
    if getattr(model, "stat_exog_list", None):
        raise NotImplementedError("Static covariates require a separate static DataFrame.")

    history_df = forecaster._prepare_dataframe(history)
    future_df = forecaster._prepare_dataframe(future)
    future_columns = ["unique_id", "ds", *(forecaster.futr_exog_list or [])]
    forecast = forecaster.model.predict(
        df=history_df,
        futr_df=future_df[future_columns],
        verbose=False,
    )
    return forecast[forecaster.model_name_].to_numpy()


def predict_darts_window(forecaster, history, future):
    """Predict one horizon with Darts using the model's past and future covariates."""
    return forecaster._forecast_from_history(history, future)


def predict_chronos_window(forecaster, history, future):
    """Predict one horizon using Chronos2 and its known future covariates."""
    return forecaster.predict(history, future_data=future)[0]


def predict_dataframe_split(forecaster, validation, test, history_length, predict_window):
    """Replay the notebook's complete test horizons with fixed historical context."""
    horizon = forecaster.h
    if len(validation) < history_length or len(test) < horizon:
        raise InsufficientPermutationData("Insufficient validation history or test horizon.")

    data = pd.concat([validation.tail(history_length), test], ignore_index=True)
    windows = []
    for offset in range(0, len(test) - horizon + 1, horizon):
        start = history_length + offset
        history = data.iloc[offset:start]
        future = data.iloc[start:start + horizon]
        predicted = np.asarray(predict_window(forecaster, history, future))
        if predicted.shape != (horizon,):
            raise ValueError(f"Expected one forecast of length {horizon}, got {predicted.shape}.")
        windows.append(predicted)
    return np.stack(windows)


def predict_transformer_split(forecaster, validation, test):
    return predict_dataframe_split(
        forecaster, validation, test, forecaster.input_size, predict_transformer_window,
    )


def predict_darts_split(forecaster, validation, test):
    return predict_dataframe_split(
        forecaster, validation, test, forecaster.input_size, predict_darts_window,
    )


def predict_chronos_split(forecaster, validation, test):
    return predict_dataframe_split(forecaster, validation, test, 24, predict_chronos_window)


def evaluate_dataframe_model(forecaster, realization, features, predict_split):
    """Compute a baseline over the same horizons that will be permuted."""
    validation = realization["validation"]
    test = realization["test"]
    predicted = predict_split(forecaster, validation, test)
    target = test[forecaster.signal_column].to_numpy()
    y_true = target[:predicted.size].reshape(predicted.shape)
    return {
        "forecaster": forecaster,
        "validation": validation,
        "test": test,
        "y_true": y_true,
        "rmse": rmse(y_true, predicted),
        "feature_columns": list(dict.fromkeys(features)),
    }


def evaluate_transformer_model(forecaster, realization):
    features = [*(forecaster.futr_exog_list or []), *(forecaster.hist_exog_list or [])]
    return evaluate_dataframe_model(forecaster, realization, features, predict_transformer_split)


def evaluate_darts_model(forecaster, realization):
    features = [*(forecaster.hist_exog_list or []), *(forecaster.futr_exog_list or [])]
    return evaluate_dataframe_model(forecaster, realization, features, predict_darts_split)


def evaluate_chronos_model(forecaster, realization):
    return evaluate_dataframe_model(
        forecaster, realization, forecaster.known_covariates_names, predict_chronos_split,
    )


def summarize_permutations(result, features, predict_permuted, n_repeats, random_state):
    """Repeat the joint shuffle and report its RMSE and relative effect."""
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least one.")
    if not features or any(feature not in result["feature_columns"] for feature in features):
        raise InsufficientPermutationData("No valid covariates to permute.")
    baseline = result["rmse"]
    if baseline == 0:
        raise InsufficientPermutationData("Baseline RMSE is zero, so percentage change is undefined.")

    rng = np.random.default_rng(random_state)
    errors = np.asarray([
        rmse(result["y_true"], predict_permuted(rng)) for _ in range(n_repeats)
    ])
    changes = 100 * (errors - baseline) / baseline
    return {
        "features": ", ".join(features),
        "baseline_rmse": baseline,
        "permuted_rmse": float(errors.mean()),
        "rmse_change_pct": float(changes.mean()),
        "rmse_change_std": float(changes.std()),
        "n_samples": len(result["y_true"]),
        "n_repeats": n_repeats,
    }


def permutation_importance(result, features, n_repeats=10, random_state=42):
    """Permute selected features globally across the sequence tensor."""
    test = result["test"]
    original = test["X"]
    feature_indices = [result["feature_columns"].index(feature) for feature in features]

    def predict_permuted(rng):
        permuted = original.copy()
        for index in feature_indices:
            values = original[:, :, index].reshape(-1)
            permuted[:, :, index] = rng.permutation(values).reshape(original.shape[:2])
        return result["forecaster"].predict({**test, "X": permuted})

    return summarize_permutations(result, features, predict_permuted, n_repeats, random_state)


def permutation_dataframe(result, features, predict_split, n_repeats, random_state):
    """Permute the selected test columns before replaying each forecast window."""
    test = result["test"]

    def predict_permuted(rng):
        permuted = test.copy()
        for feature in features:
            permuted[feature] = rng.permutation(test[feature].to_numpy())
        return predict_split(result["forecaster"], result["validation"], permuted)

    return summarize_permutations(result, features, predict_permuted, n_repeats, random_state)


def permutation_transformer(result, features, n_repeats=10, random_state=42):
    return permutation_dataframe(result, features, predict_transformer_split, n_repeats, random_state)


def permutation_darts(result, features, n_repeats=10, random_state=42):
    return permutation_dataframe(result, features, predict_darts_split, n_repeats, random_state)


def permutation_chronos(result, features, n_repeats=10, random_state=42):
    return permutation_dataframe(result, features, predict_chronos_split, n_repeats, random_state)


EVALUATION_FUNCTIONS = {
    **dict.fromkeys(SEQUENCE_MODELS, evaluate_test_model),
    **dict.fromkeys(TRANSFORMER_MODELS, evaluate_transformer_model),
    **dict.fromkeys(DARTS_MODELS, evaluate_darts_model),
    **dict.fromkeys(CHRONOS_MODELS, evaluate_chronos_model),
}

PERMUTATION_FUNCTIONS = {
    **dict.fromkeys(SEQUENCE_MODELS, permutation_importance),
    **dict.fromkeys(TRANSFORMER_MODELS, permutation_transformer),
    **dict.fromkeys(DARTS_MODELS, permutation_darts),
    **dict.fromkeys(CHRONOS_MODELS, permutation_chronos),
}


def fit_and_permute(benchmark, model, forecaster_class, parameters, realization, excluded_features):
    """Train and evaluate the model with the notebook's method-specific dispatch."""
    forecaster = None
    result = None
    working_directory = Path.cwd()
    # Keep Chronos2 artifacts in the working directory, as in the notebook.
    if model in CHRONOS_MODELS:
        run_directory = nullcontext(working_directory)
    else:
        run_directory = TemporaryDirectory(prefix="ev_bench_permutation_")

    with run_directory as directory:
        os.chdir(directory)
        try:
            forecaster = train_forecaster(model, forecaster_class, parameters, realization)
            result = EVALUATION_FUNCTIONS[model](forecaster, realization)
            features = [feature for feature in result["feature_columns"] if feature not in excluded_features]
            return PERMUTATION_FUNCTIONS[model](result, features)
        finally:
            os.chdir(working_directory)
            del result, forecaster
            if model in {"LSTM", "GRU", "TCN"}:
                benchmark.tf.keras.backend.clear_session()
            gc.collect()


def run_all_permutations():
    """Recreate the notebook's analysis using saved hyperparameters."""
    import train_models as benchmark
    from hyperparameter_tuning import load_tuning_results

    levels = {dataset: [30, 90] for dataset in EXCLUDED_FEATURES}
    realization_counts = {dataset: [1, 1] for dataset in EXCLUDED_FEATURES}
    cached = load_tuning_results("hyperparameter_tuning_results.txt")
    forecasting_data = benchmark.build_forecasting_data(
        aggregation_levels=levels,
        realization_counts=realization_counts,
    )

    model_classes = SEQUENCE_MODELS | TRANSFORMER_MODELS | DARTS_MODELS | CHRONOS_MODELS
    rows = []
    for dataset, dataset_data in forecasting_data.items():
        for model in MODELS_TO_RUN:
            class_name = model_classes[model]
            input_type = "sequences" if model in SEQUENCE_MODELS else "dataframes"
            inputs = dataset_data[input_type]
            if model in CHRONOS_MODELS:
                parameters = benchmark.fixed_parameters(dataset, model, inputs)
            else:
                parameters = cached.get(dataset, {}).get(model, {}).get("parameters") or {}

            forecaster_class = getattr(benchmark, class_name)
            for aggregation, realizations in inputs.items():
                label = f"{dataset} / {model} / N={aggregation}"
                if aggregation not in parameters:
                    print(f"Skipped {label}: no saved hyperparameters.")
                    continue
                try:
                    importance = fit_and_permute(
                        benchmark, model, forecaster_class, parameters[aggregation],
                        realizations[0], EXCLUDED_FEATURES[dataset],
                    )
                except InsufficientPermutationData as error:
                    print(f"Skipped {label}: {error}")
                    continue
                rows.append({
                    "dataset": dataset,
                    "model": model,
                    "aggregation": aggregation,
                    "realization": 0,
                    "model_index": 0,
                    **importance,
                })
                print(f"{label}: {importance['rmse_change_pct']:.2f}%")

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    results = run_all_permutations()
    if results.empty:
        parser.exit(1, "No valid permutation results.\n")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    output = args.results_dir / PERMUTATION_RESULTS_FILE
    with TemporaryDirectory(dir=args.results_dir) as temporary:
        staged = Path(temporary) / output.name
        results.to_csv(staged, index=False)
        staged.replace(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
