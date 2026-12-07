import numpy as np
import pandas as pd
import torch

from codecarbon import EmissionsTracker
from forecasters import BaseForecaster
from darts import TimeSeries
from darts.models import DLinearModel, NLinearModel

from pytorch_lightning.callbacks.early_stopping import (
    EarlyStopping
)

# Only needed if DLinear is in a different file:
# from forecasters import BaseForecaster


class DLinearForecaster(BaseForecaster):
    """
    Darts DLinear forecaster.

    Historical exogenous variables:
        hist_exog_list -> past_covariates

    Future-known exogenous variables:
        futr_exog_list -> future_covariates
    """

    def __init__(
        self,
        h=24,
        input_size=24,
        signal_column="energy",
        timestamp_column="timestamp",
        freq="h",
        hist_exog_list=None,
        futr_exog_list=None,
        kernel_size=25,
        const_init=True,
        shared_weights=False,
        learning_rate=0.001,
        loss="mse",
        epochs=120,
        batch_size=32,
        patience=10,
        nr_epochs_val_period=1,
        random_seed=42,
        verbose=0,
        enable_progress_bar=False,
        accelerator=(
            "gpu"
            if torch.cuda.is_available()
            else "cpu"
        ),
    ):
        super().__init__()

        if h < 1:
            raise ValueError(
                "h must be positive."
            )

        if input_size < 1:
            raise ValueError(
                "input_size must be positive."
            )

        if kernel_size < 1:
            raise ValueError(
                "kernel_size must be positive."
            )

        self.h = h
        self.input_size = input_size

        self.signal_column = signal_column
        self.timestamp_column = timestamp_column
        self.freq = freq

        self.hist_exog_list = (
            list(hist_exog_list)
            if hist_exog_list is not None
            else None
        )

        self.futr_exog_list = (
            list(futr_exog_list)
            if futr_exog_list is not None
            else None
        )

        self.kernel_size = kernel_size
        self.const_init = const_init
        self.shared_weights = shared_weights

        self.learning_rate = learning_rate
        self.loss = loss

        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience

        self.nr_epochs_val_period = (
            nr_epochs_val_period
        )

        self.random_seed = random_seed

        self.verbose = verbose

        self.enable_progress_bar = (
            enable_progress_bar
        )

        self.accelerator = accelerator

        self.model_name_ = "DLinear"

        self.model = None

        # Used by predict()
        self._fit_history = None

        # Darts ignores covariates when
        # shared_weights=True.
        if (
            self.shared_weights
            and (
                self.hist_exog_list
                or self.futr_exog_list
            )
        ):
            raise ValueError(
                "shared_weights=True ignores covariates "
                "in Darts DLinear. Use "
                "shared_weights=False when using "
                "exogenous variables."
            )

    # --------------------------------------------------
    # Loss
    # --------------------------------------------------

    def _get_loss(self):

        if isinstance(
            self.loss,
            torch.nn.Module,
        ):
            return self.loss

        if self.loss == "mse":
            return torch.nn.MSELoss()

        if self.loss == "mae":
            return torch.nn.L1Loss()

        raise ValueError(
            "loss must be 'mse', 'mae', "
            "or a torch.nn.Module."
        )

    # --------------------------------------------------
    # Data preparation
    # --------------------------------------------------

    def _prepare_dataframe(
            self,
            data,
    ):

        df = data.copy()

        required_columns = {
            self.timestamp_column,
            self.signal_column,
        }

        if self.hist_exog_list is not None:
            required_columns.update(
                self.hist_exog_list
            )

        if self.futr_exog_list is not None:
            required_columns.update(
                self.futr_exog_list
            )

        missing_columns = (
            required_columns
            .difference(df.columns)
        )

        if missing_columns:
            raise KeyError(
                "Missing required columns: "
                f"{sorted(missing_columns)}"
            )

        # Keep timestamp available in the dataframe,
        # but do not use it as the Darts time index.
        df[self.timestamp_column] = (
            pd.to_datetime(
                df[self.timestamp_column]
            )
        )

        # Data is already chronologically ordered
        # before entering the model.
        df = df.reset_index(
            drop=True
        )

        return df

    def _to_timeseries(
            self,
            data,
            value_columns,
    ):

        if value_columns is None:
            return None

        value_columns = list(
            value_columns
        )

        if len(value_columns) == 0:
            return None

        df = self._prepare_dataframe(
            data
        )

        values = df[
            value_columns
        ].to_numpy()

        return TimeSeries.from_times_and_values(
            times=pd.RangeIndex(
                start=0,
                stop=len(df),
                step=1,
            ),
            values=values,
            columns=value_columns,
        )


    def _target_series(
        self,
        data,
    ):

        return self._to_timeseries(
            data=data,
            value_columns=[
                self.signal_column
            ],
        )

    def _past_covariates(
        self,
        data,
    ):

        return self._to_timeseries(
            data=data,
            value_columns=(
                self.hist_exog_list
            ),
        )

    def _future_covariates(
        self,
        data,
    ):

        return self._to_timeseries(
            data=data,
            value_columns=(
                self.futr_exog_list
            ),
        )

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    def _create_dlinear_model(self):

        callbacks = []

        if self.patience is not None:

            callbacks.append(
                EarlyStopping(
                    monitor="val_loss",
                    patience=self.patience,
                    mode="min",
                )
            )

        trainer_kwargs = {

            "accelerator":
                self.accelerator,

            "devices": 1,

            "callbacks":
                callbacks,

            "enable_progress_bar":
                self.enable_progress_bar,

            "enable_model_summary":
                self.verbose > 0,

            "logger": False,
        }

        return DLinearModel(

            input_chunk_length=(
                self.input_size
            ),

            output_chunk_length=(
                self.h
            ),

            shared_weights=(
                self.shared_weights
            ),

            kernel_size=(
                self.kernel_size
            ),

            const_init=(
                self.const_init
            ),

            loss_fn=(
                self._get_loss()
            ),

            optimizer_kwargs={
                "lr": self.learning_rate
            },

            batch_size=(
                self.batch_size
            ),

            n_epochs=(
                self.epochs
            ),

            nr_epochs_val_period=(
                self.nr_epochs_val_period
            ),

            random_state=(
                self.random_seed
            ),

            save_checkpoints=True,

            force_reset=True,

            pl_trainer_kwargs=(
                trainer_kwargs
            ),
            use_reversible_instance_norm=False,
        )

    def build_model(
        self,
        realization,
    ):

        self.model = (
            self._create_dlinear_model()
        )

    # --------------------------------------------------
    # Fit
    # --------------------------------------------------

    def fit(
        self,
        train_data,
        validation_data=None,
    ):

        if (
            validation_data is None
            and self.patience is not None
        ):
            raise ValueError(
                "validation_data is required "
                "when early stopping is enabled."
            )

        if self.model is None:
            self.model = (
                self._create_dlinear_model()
            )

        train_target = (
            self._target_series(
                train_data
            )
        )

        train_past_covariates = (
            self._past_covariates(
                train_data
            )
        )

        train_future_covariates = (
            self._future_covariates(
                train_data
            )
        )

        fit_kwargs = {

            "series":
                train_target,

            "past_covariates":
                train_past_covariates,

            "future_covariates":
                train_future_covariates,

            "verbose":
                self.verbose > 0,
        }

        if validation_data is not None:

            fit_kwargs.update({

                "val_series":
                    self._target_series(
                        validation_data
                    ),

                "val_past_covariates":
                    self._past_covariates(
                        validation_data
                    ),

                "val_future_covariates":
                    self._future_covariates(
                        validation_data
                    ),
            })

        self.model.fit(
            **fit_kwargs, load_best=True,
        )

        self._fit_history = (
            self._prepare_dataframe(
                train_data
            )
        )

        # Darts has no Keras-style
        # history dictionary here.
        return {}

    # --------------------------------------------------
    # Single forecast
    # --------------------------------------------------

    def _forecast_from_history(
        self,
        history_data,
        future_window,
    ):

        if self.model is None:
            raise RuntimeError(
                "The model must be fitted "
                "before prediction."
            )

        history_data = (
            self._prepare_dataframe(
                history_data
            )
        )

        future_window = (
            self._prepare_dataframe(
                future_window
            )
        )

        if (
            len(history_data)
            < self.input_size
        ):
            raise ValueError(
                "History must contain at least "
                f"{self.input_size} rows."
            )

        if (
            len(future_window)
            < self.h
        ):
            raise ValueError(
                "future_window must contain "
                f"at least {self.h} rows."
            )

        future_window = (
            future_window
            .iloc[:self.h]
            .copy()
            .reset_index(drop=True)
        )

        # ----------------------------------------------
        # Historical target
        # ----------------------------------------------

        target_history = (
            self._target_series(
                history_data
            )
        )

        # ----------------------------------------------
        # Historical covariates
        # ----------------------------------------------

        past_covariates = (
            self._past_covariates(
                history_data
            )
        )

        # ----------------------------------------------
        # Future-known covariates
        #
        # Darts needs their historical values plus
        # values covering the forecast horizon.
        # ----------------------------------------------

        future_covariates = None

        if self.futr_exog_list is not None:

            future_covariate_data = (
                pd.concat(
                    [
                        history_data,
                        future_window,
                    ],
                    ignore_index=True,
                )
            )

            future_covariates = (
                self._future_covariates(
                    future_covariate_data
                )
            )

        prediction = (
            self.model.predict(

                n=self.h,

                series=target_history,

                past_covariates=(
                    past_covariates
                ),

                future_covariates=(
                    future_covariates
                ),

                verbose=False,
            )
        )

        values = np.asarray(
            prediction.values()
        ).reshape(-1)

        if len(values) != self.h:
            raise RuntimeError(
                "Unexpected DLinear "
                "prediction shape."
            )

        return values

    def predict(
        self,
        split_data,
    ):

        if self._fit_history is None:
            raise RuntimeError(
                "The model must be fitted "
                "before prediction."
            )

        predictions = (
            self._forecast_from_history(
                history_data=(
                    self._fit_history
                ),
                future_window=(
                    split_data
                ),
            )
        )

        return predictions.reshape(
            1,
            -1,
        )

    # --------------------------------------------------
    # Rolling prediction
    # --------------------------------------------------

    def _rolling_predict(
        self,
        history_data,
        evaluation_data,
    ):

        if self.model is None:
            raise RuntimeError(
                "The model must be fitted "
                "before prediction."
            )

        history_data = (
            self._prepare_dataframe(
                history_data
            )
        )

        evaluation_data = (
            self._prepare_dataframe(
                evaluation_data
            )
        )

        if (
            len(evaluation_data)
            < self.h
        ):
            raise ValueError(
                "Evaluation data must contain "
                f"at least {self.h} rows."
            )

        y_true = []
        y_pred = []

        final_start = (
            len(evaluation_data)
            - self.h
        )

        for start in range(
            0,
            final_start + 1,
            self.h,
        ):

            # Everything before the forecast
            # origin is known.
            current_history = pd.concat(
                [
                    history_data,

                    evaluation_data.iloc[
                        :start
                    ],
                ],
                ignore_index=True,
            )

            future_window = (
                evaluation_data.iloc[
                    start:start + self.h
                ]
                .copy()
                .reset_index(drop=True)
            )

            predictions = (
                self._forecast_from_history(

                    history_data=(
                        current_history
                    ),

                    future_window=(
                        future_window
                    ),
                )
            )

            y_true.append(
                future_window[
                    self.signal_column
                ].to_numpy()
            )

            y_pred.append(
                predictions
            )

        return (
            np.stack(y_true),
            np.stack(y_pred),
        )

    # --------------------------------------------------
    # Validation run
    # --------------------------------------------------

    def run_validation(
        self,
        realization,
    ):

        train_data = (
            realization["train"]
        )

        validation_data = (
            realization["validation"]
        )

        self.model = None
        self._fit_history = None

        training_history = self.fit(
            train_data=train_data,
            validation_data=validation_data,
        )

        (
            y_validation,
            validation_predictions,
        ) = self._rolling_predict(

            history_data=train_data,

            evaluation_data=(
                validation_data
            ),
        )

        validation_metrics = (
            self.evaluate(

                y_true=y_validation,

                y_pred=(
                    validation_predictions
                ),
            )
        )

        return {

            "model":
                self.model,

            "training_history":
                training_history,

            "validation": {

                "metrics":
                    validation_metrics,
            },
        }

    # --------------------------------------------------
    # Full run
    # --------------------------------------------------

    def run(
        self,
        realization,
    ):

        train_data = (
            realization["train"]
        )

        validation_data = (
            realization["validation"]
        )

        test_data = (
            realization["test"]
        )

        self.model = None
        self._fit_history = None

        # ----------------------------------------------
        # Training
        # ----------------------------------------------

        train_tracker = (
            EmissionsTracker(
                save_to_file=False,
                log_level="critical",
            )
        )

        train_tracker.start()

        training_history = self.fit(

            train_data=train_data,

            validation_data=(
                validation_data
            ),
        )

        train_tracker.stop()

        # ----------------------------------------------
        # Validation
        # ----------------------------------------------

        (
            y_validation,
            validation_predictions,
        ) = self._rolling_predict(

            history_data=train_data,

            evaluation_data=(
                validation_data
            ),
        )

        validation_metrics = (
            self.evaluate(

                y_true=y_validation,

                y_pred=(
                    validation_predictions
                ),
            )
        )

        # ----------------------------------------------
        # Test
        # ----------------------------------------------

        test_history = pd.concat(
            [
                train_data,
                validation_data,
            ],
            ignore_index=True,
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

        test_metrics = self.evaluate(

            y_true=y_test,

            y_pred=test_predictions,
        )

        if (
            "energy_scaler"
            not in realization
        ):
            raise KeyError(
                "Realization does not contain "
                "'energy_scaler'."
            )

        test_metrics_inv = (
            self.evaluate(

                y_true=y_test,

                y_pred=test_predictions,

                energy_scaler=(
                    realization[
                        "energy_scaler"
                    ]
                ),
            )
        )

        # ----------------------------------------------
        # Train
        # ----------------------------------------------

        (
            y_train,
            train_predictions,
        ) = self._rolling_predict(

            history_data=(
                train_data.iloc[
                    :self.input_size
                ]
                .copy()
                .reset_index(drop=True)
            ),

            evaluation_data=(
                train_data.iloc[
                    self.input_size:
                ]
                .copy()
                .reset_index(drop=True)
            ),
        )

        train_metrics = (
            self.evaluate(

                y_true=y_train,

                y_pred=train_predictions,
            )
        )

        return {

            "model":
                self.model,

            "training_history":
                training_history,

            "validation": {

                "metrics":
                    validation_metrics,
            },

            "test": {

                "metrics":
                    test_metrics,

                "metrics_inv":
                    test_metrics_inv,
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

                "y_true":
                    np.asarray(
                        y_test,
                        dtype=np.float64,
                    )
                    .round(3)
                    .tolist(),

                "y_pred":
                    np.asarray(
                        test_predictions,
                        dtype=np.float64,
                    )
                    .round(3)
                    .tolist(),
            },

            "train": {

                "metrics":
                    train_metrics,
            },

            "energy_consumed": round(

                train_tracker
                .final_emissions_data
                .energy_consumed
                * 1000,

                8,
            ),

            "time_spent": round(

                train_tracker
                .final_emissions_data
                .duration,

                8,
            ),
        }


class NLinearForecaster(DLinearForecaster):
    """
    Darts NLinear forecaster.

    Uses the same DataFrame handling, covariate handling,
    rolling prediction, evaluation, and run structure as
    DLinearForecaster.

    Historical exogenous variables:
        hist_exog_list -> past_covariates

    Future-known exogenous variables:
        futr_exog_list -> future_covariates
    """

    def __init__(
        self,
        h=24,
        input_size=24,
        signal_column="energy",
        timestamp_column="timestamp",
        freq="h",
        hist_exog_list=None,
        futr_exog_list=None,
        const_init=True,
        normalize=True,
        shared_weights=False,
        learning_rate=0.001,
        loss="mse",
        epochs=120,
        batch_size=32,
        patience=10,
        nr_epochs_val_period=1,
        random_seed=42,
        verbose=0,
        enable_progress_bar=False,
        accelerator=(
            "gpu"
            if torch.cuda.is_available()
            else "cpu"
        ),
    ):

        # Reuse all common Darts linear-model logic.
        #
        # kernel_size is irrelevant for NLinear,
        # but DLinearForecaster requires it in its
        # constructor, so we pass a harmless value.
        super().__init__(
            h=h,
            input_size=input_size,
            signal_column=signal_column,
            timestamp_column=timestamp_column,
            freq=freq,
            hist_exog_list=hist_exog_list,
            futr_exog_list=futr_exog_list,
            kernel_size=1,
            const_init=const_init,
            shared_weights=shared_weights,
            learning_rate=learning_rate,
            loss=loss,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            nr_epochs_val_period=(
                nr_epochs_val_period
            ),
            random_seed=random_seed,
            verbose=verbose,
            enable_progress_bar=(
                enable_progress_bar
            ),
            accelerator=accelerator,
        )

        self.normalize = normalize

        self.model_name_ = "NLinear"

    def _create_dlinear_model(self):

        callbacks = []

        if self.patience is not None:

            callbacks.append(
                EarlyStopping(
                    monitor="val_loss",
                    patience=self.patience,
                    mode="min",
                )
            )

        trainer_kwargs = {
            "accelerator":
                self.accelerator,

            "devices":
                1,

            "callbacks":
                callbacks,

            "enable_progress_bar":
                self.enable_progress_bar,

            "enable_model_summary":
                self.verbose > 0,

            "logger":
                False,
        }

        return NLinearModel(

            # 24-hour lookback
            input_chunk_length=(
                self.input_size
            ),

            # Direct 24-hour prediction
            output_chunk_length=(
                self.h
            ),

            # Must remain False when
            # covariates are used.
            shared_weights=(
                self.shared_weights
            ),

            const_init=(
                self.const_init
            ),

            # Core NLinear operation:
            # subtract last input value,
            # forecast, then add it back.
            normalize=(
                self.normalize
            ),

            # Separate from NLinear's own
            # normalization above.
            use_reversible_instance_norm=False,

            loss_fn=(
                self._get_loss()
            ),

            optimizer_kwargs={
                "lr":
                    self.learning_rate
            },

            batch_size=(
                self.batch_size
            ),

            n_epochs=(
                self.epochs
            ),

            nr_epochs_val_period=(
                self.nr_epochs_val_period
            ),

            random_state=(
                self.random_seed
            ),

            save_checkpoints=True,

            force_reset=True,

            pl_trainer_kwargs=(
                trainer_kwargs
            ),
        )

