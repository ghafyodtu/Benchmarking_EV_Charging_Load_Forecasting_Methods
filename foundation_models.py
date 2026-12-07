import tempfile
from forecasters import BaseForecaster
import numpy as np
import pandas as pd

from autogluon.timeseries import (
    TimeSeriesDataFrame,
    TimeSeriesPredictor,
)
from codecarbon import EmissionsTracker


class Chronos2Forecaster(BaseForecaster):
    """
    AutoGluon Chronos-2 zero-shot forecaster.

    Chronos-2 is loaded once for each realization. No dataset-specific
    fine-tuning is performed.

    Validation forecasts use the training split as initial history.

    Test forecasts use the combined training and validation splits as
    initial history.

    Forecast origins advance by ``prediction_step_size`` rows. For hourly
    day-ahead forecasting, both ``h`` and ``prediction_step_size`` should
    normally be 24.

    Expected realization structure
    ------------------------------
    {
        "train": pandas.DataFrame,
        "validation": pandas.DataFrame,
        "test": pandas.DataFrame,
    }
    """

    def __init__(
            self,
            h=24,
            signal_column="energy",
            timestamp_column="timestamp",
            freq="h",
            known_covariates_names=None,
            model_path="autogluon/chronos-2",
            batch_size=32,
            prediction_step_size=24,
            predictor_path="chronos2_predictor",
            device=None,
            verbose=0,
            random_seed=None,

    ):
        super().__init__()

        self.h = h
        self.signal_column = signal_column
        self.timestamp_column = timestamp_column
        self.freq = freq

        self.known_covariates_names = (
            []
            if known_covariates_names is None
            else list(known_covariates_names)
        )

        self.model_path = model_path
        self.batch_size = batch_size
        self.prediction_step_size = prediction_step_size
        self.predictor_path = predictor_path
        self.device = device
        self.verbose = verbose
        self.random_seed = random_seed

        self.model_name_ = "Chronos2"

        self.model = None


    def _prepare_dataframe(self, data):
        """
        Convert one chronological pandas DataFrame to the format required
        by AutoGluon.

        The returned DataFrame contains:

        - item_id
        - timestamp
        - target
        - known covariates
        """

        df = data.copy()

        if self.timestamp_column is None:
            timestamps = pd.to_datetime(
                df.index
            )
        else:
            timestamps = pd.to_datetime(
                df[self.timestamp_column]
            )

        if self.signal_column != "target":
            df = df.rename(
                columns={
                    self.signal_column: "target",
                }
            )

        df[self.timestamp_column] = timestamps
        df["item_id"] = "series_0"

        df = df.sort_values(
            self.timestamp_column
        )

        df = df.reset_index(
            drop=True
        )

        return df

    def _to_timeseries_dataframe(self, data):
        """
        Convert a prepared pandas DataFrame to TimeSeriesDataFrame.
        """

        return TimeSeriesDataFrame.from_data_frame(
            data,
            id_column="item_id",
            timestamp_column=self.timestamp_column,
        )

    def _combine_splits(self, *splits):
        """
        Concatenate chronological splits.
        """

        combined_df = pd.concat(
            splits,
            ignore_index=True,
        )

        combined_df = combined_df.sort_values(
            self.timestamp_column
        )

        return combined_df.reset_index(
            drop=True
        )

    def build_model(self, realization):
        """
        Create the AutoGluon TimeSeriesPredictor.
        """
        self.model = None
        self.model = TimeSeriesPredictor(
            target="target",
            prediction_length=self.h,
            known_covariates_names=(
                self.known_covariates_names
            ),
            freq=self.freq,
            eval_metric="RMSE",
            quantile_levels=[0.5],
            path=self.predictor_path,
            verbosity=self.verbose,
            cache_predictions=False,
        )

    def fit(
            self,
            train_data,
            validation_data=None,
    ):
        """
        Load Chronos-2 in zero-shot mode.

        No fine-tuning or dataset-specific weight optimization is
        performed. ``validation_data`` is not used for training.
        """

        if self.model is None:
            self.build_model(None)

        train_df = self._prepare_dataframe(
            train_data
        )

        chronos_train_df = (
            self._to_timeseries_dataframe(
                train_df
            )
        )

        chronos_parameters = {
            "model_path": self.model_path,
            "fine_tune": False,
            "batch_size": self.batch_size,

        }

        if self.device is not None:
            chronos_parameters["device"] = (
                self.device
            )

        seed = (
            42
            if self.random_seed is None
            else self.random_seed
        )

        self.model.fit(
            train_data=chronos_train_df,
            hyperparameters={
                "Chronos2": chronos_parameters,
            },
            skip_model_selection=True,
            enable_ensemble=False,
            random_seed=seed,
            verbosity=self.verbose,
        )
        self.model.persist(models="best")
        return {}

    def predict(
            self,
            split_data,
            future_data=None,
    ):
        """
        Produce one day-ahead forecast from the already loaded model.

        Parameters
        ----------
        split_data : pandas.DataFrame
            Historical observations available at the forecast origin.

        future_data : pandas.DataFrame
            The next ``h`` rows containing timestamps and known future
            covariates.

        Returns
        -------
        ndarray
            Forecast with shape ``(1, h)``.
        """

        if future_data is None:
            raise ValueError(
                "future_data must be supplied for "
                "Chronos-2 prediction."
            )

        if len(future_data) != self.h:
            raise ValueError(
                "future_data must contain exactly "
                f"{self.h} rows. Received "
                f"{len(future_data)}."
            )

        history_df = self._prepare_dataframe(
            split_data
        )

        future_df = self._prepare_dataframe(
            future_data
        )

        history_ts = (
            self._to_timeseries_dataframe(
                history_df
            )
        )

        future_covariate_columns = [
            "item_id",
            self.timestamp_column,
        ] + self.known_covariates_names

        future_covariates_df = future_df[
            future_covariate_columns
        ].copy()

        future_covariates_ts = (
            self._to_timeseries_dataframe(
                future_covariates_df
            )
        )

        seed = (
            42
            if self.random_seed is None
            else self.random_seed
        )

        predictions_df = self.model.predict(
            data=history_ts,
            known_covariates=future_covariates_ts,
            use_cache=False,
            random_seed=seed,
        )

        predictions = predictions_df[
            "mean"
        ].to_numpy()

        if len(predictions) != self.h:
            raise ValueError(
                "Unexpected Chronos-2 output length. "
                f"Expected {self.h}, received "
                f"{len(predictions)}."
            )

        return predictions.reshape(
            1,
            self.h,
        )

    def _rolling_predict(
            self,
            history_data,
            evaluation_data,
    ):
        """
        Generate rolling day-ahead forecasts.

        Earlier observed values from the evaluation period are added to
        the history before each subsequent forecast. Model weights are
        never updated.

        Incomplete final forecast horizons are ignored.

        Returns
        -------
        tuple
            y_true and y_pred arrays with shape
            ``(n_forecast_origins, h)``.
        """
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()

        history_df = self._prepare_dataframe(
            history_data
        )

        evaluation_df = self._prepare_dataframe(
            evaluation_data
        )

        n_windows = (
            len(evaluation_df)
            - self.h
            + 1
        )

        if n_windows <= 0:
            raise ValueError(
                "The evaluation split must contain "
                f"at least {self.h} rows."
            )

        y_true_list = []
        y_pred_list = []

        for start in range(
                0,
                n_windows,
                self.prediction_step_size,
        ):
            previous_observations = (
                evaluation_df.iloc[:start]
            )

            current_history = pd.concat(
                [
                    history_df,
                    previous_observations,
                ],
                ignore_index=True,
            )

            future_window = evaluation_df.iloc[
                start:start + self.h
            ].copy()

            predictions = self.predict(
                split_data=current_history,
                future_data=future_window,
            )

            y_true_list.append(
                future_window[
                    "target"
                ].to_numpy()
            )

            y_pred_list.append(
                predictions[0]
            )

        y_true = np.stack(
            y_true_list
        )

        y_pred = np.stack(
            y_pred_list
        )

        return y_true, y_pred

    def run_validation(self, realization):
        """
        Load Chronos-2 once and evaluate the validation split.

        The training split is the initial forecast history.
        """

        train_data = realization["train"]
        validation_data = realization["validation"]

        self.build_model(realization)

        training_history = self.fit(
            train_data=train_data,
            validation_data=None,
        )

        (
            y_validation,
            validation_predictions,
        ) = self._rolling_predict(
            history_data=train_data,
            evaluation_data=validation_data,
        )

        validation_metrics = self.evaluate(
            y_true=y_validation,
            y_pred=validation_predictions,
        )

        return {
            "model": self.model,
            "training_history": training_history,
            "validation": {
                "metrics": validation_metrics,
            },
        }

    def run(self, realization):
        """
        Run zero-shot validation and test evaluation.

        Chronos-2 is loaded once.

        Validation
        ----------
        Initial history:
            train

        Evaluation period:
            validation

        Test
        ----
        Initial history:
            train + validation

        Evaluation period:
            test
        """

        train_data = realization["train"]
        validation_data = realization["validation"]
        test_data = realization["test"]

        self.build_model(realization)

        train_tracker = EmissionsTracker(
            save_to_file=False,
            log_level="critical",
        )
        train_tracker.start()

        training_history = self.fit(
            train_data=train_data,
            validation_data=None,
        )
        train_tracker.stop()

        # (
        #     y_validation,
        #     validation_predictions,
        # ) = self._rolling_predict(
        #     history_data=train_data,
        #     evaluation_data=validation_data,
        # )

        test_history = self._combine_splits(
            train_data,
            validation_data,
        )

        inference_tracker = EmissionsTracker(
            save_to_file=False,
            log_level="critical",
            measure_power_secs=1,
        )

        inference_tracker.start()

        (
            y_test,
            test_predictions,
        ) = self._rolling_predict(
            history_data=test_history,
            evaluation_data=test_data,
        )

        inference_tracker.stop()

        # validation_metrics = self.evaluate(
        #     y_true=y_validation,
        #     y_pred=validation_predictions,
        # )

        test_metrics = self.evaluate(
            y_true=y_test,
            y_pred=test_predictions,
        )

        test_metrics_inv = self.evaluate(
            y_true=y_test,
            y_pred=test_predictions,
            energy_scaler=realization[
                "energy_scaler"
            ],
        )

        return {
            "model": self.model,
            "training_history": training_history,
            "validation": {
                "metrics": {},
            },
            "test": {
                "metrics": test_metrics,
                "metrics_inv": test_metrics_inv,

                "inference_energy_consumed": round(
                    inference_tracker.final_emissions_data.energy_consumed * 1000, 8
                ),
                "inference_time_spent": round(
                    inference_tracker.final_emissions_data.duration, 8
                ),
                "inference_time_per_sample": round(
                    inference_tracker.final_emissions_data.duration
                    / len(y_test), 8
                ),
            },
            "preds": {
                "y_true": np.asarray(y_test, dtype=np.float64).round(3).tolist(),
                "y_pred": np.asarray(test_predictions, dtype=np.float64).round(3).tolist(),
            },
            "energy_consumed": round(train_tracker.final_emissions_data.energy_consumed * 1000, 8),
            "time_spent": round(train_tracker.final_emissions_data.duration, 8),
        }
