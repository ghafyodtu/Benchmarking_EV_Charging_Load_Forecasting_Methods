import numpy as np
import pandas as pd
from forecasters import BaseForecaster
from neuralforecast import NeuralForecast
from neuralforecast.models import TFT
from neuralforecast.losses.pytorch import MAE, MSE
from neuralforecast.models import Autoformer
from codecarbon import EmissionsTracker
import torch


class TFTForecaster(BaseForecaster):
    """
    NeuralForecast Temporal Fusion Transformer forecaster.

    The forecaster receives one realization containing chronological
    pandas DataFrames.

    Expected realization structure
    ------------------------------
    {
        "train": train_df,
        "validation": validation_df,
        "test": test_df,
    }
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
            stat_exog_list=None,
            hidden_size=128,
            n_head=4,
            attn_dropout=0.0,
            grn_activation="ReLU",
            n_rnn_layers=1,
            rnn_type="lstm",
            one_rnn_initial_state=False,
            dropout=0.1,
            learning_rate=0.001,
            loss="mse",
            max_steps=500,
            early_stop_patience_steps=5,
            val_check_steps=50,
            batch_size=32,
            valid_batch_size=None,
            windows_batch_size=1024,
            inference_windows_batch_size=1024,
            scaler_type="identity",
            random_seed=None,
            verbose=0,
            enable_progress_bar=False,
            accelerator=("gpu" if torch.cuda.is_available() else "cpu")
    ):
        super().__init__()

        self.h = h
        self.input_size = input_size

        self.signal_column = signal_column
        self.timestamp_column = timestamp_column
        self.freq = freq

        self.hist_exog_list = hist_exog_list
        self.futr_exog_list = futr_exog_list
        self.stat_exog_list = stat_exog_list

        self.hidden_size = hidden_size
        self.n_head = n_head
        self.attn_dropout = attn_dropout
        self.grn_activation = grn_activation

        self.n_rnn_layers = n_rnn_layers
        self.rnn_type = rnn_type
        self.one_rnn_initial_state = (
            one_rnn_initial_state
        )

        self.dropout = dropout
        self.learning_rate = learning_rate
        self.loss = loss
        self.max_steps = max_steps

        self.early_stop_patience_steps = (
            early_stop_patience_steps
        )

        self.val_check_steps = val_check_steps
        self.batch_size = batch_size
        self.valid_batch_size = valid_batch_size
        self.windows_batch_size = windows_batch_size

        self.inference_windows_batch_size = (
            inference_windows_batch_size
        )

        self.scaler_type = scaler_type
        self.random_seed = random_seed
        self.verbose = verbose
        self.enable_progress_bar = enable_progress_bar
        self.model_name_ = "TFT"

        self.model = None
        self.tft_model = None
        self.accelerator = accelerator

    def _get_loss(self):
        """
        Convert the loss name to a NeuralForecast loss object.
        """

        if self.loss == "mse":
            return MSE()

        if self.loss == "mae":
            return MAE()

        return self.loss

    def _prepare_dataframe(
            self,
            data,
            unique_id="series_0",
    ):
        """
        Convert one chronological split to NeuralForecast format.

        NeuralForecast expects the columns:

        - unique_id
        - ds
        - y
        - exogenous feature columns
        """

        df = data.copy()

        timestamps = pd.to_datetime(
            df[self.timestamp_column]
        )

        df = df.drop(
            columns=[self.timestamp_column]
        )

        df = df.reset_index(drop=True)

        df = df.rename(
            columns={
                self.signal_column: "y",
            }
        )

        df.insert(
            0,
            "ds",
            timestamps.to_numpy(),
        )

        df.insert(
            0,
            "unique_id",
            unique_id,
        )

        return df

    def _create_tft_model(self):
        """
        Create the NeuralForecast TFT model.
        """

        random_seed = (
            1
            if self.random_seed is None
            else self.random_seed
        )

        return TFT(
            h=self.h,
            input_size=self.input_size,
            stat_exog_list=self.stat_exog_list,
            hist_exog_list=self.hist_exog_list,
            futr_exog_list=self.futr_exog_list,
            hidden_size=self.hidden_size,
            n_head=self.n_head,
            attn_dropout=self.attn_dropout,
            grn_activation=self.grn_activation,
            n_rnn_layers=self.n_rnn_layers,
            rnn_type=self.rnn_type,
            one_rnn_initial_state=(
                self.one_rnn_initial_state
            ),
            dropout=self.dropout,
            loss=self._get_loss(),
            max_steps=self.max_steps,
            learning_rate=self.learning_rate,
            early_stop_patience_steps=(
                self.early_stop_patience_steps
            ),
            val_check_steps=self.val_check_steps,
            batch_size=self.batch_size,
            valid_batch_size=self.valid_batch_size,
            windows_batch_size=(
                self.windows_batch_size
            ),
            inference_windows_batch_size=(
                self.inference_windows_batch_size
            ),
            scaler_type=self.scaler_type,
            random_seed=random_seed,
            alias=self.model_name_,
            enable_progress_bar=self.enable_progress_bar,
            logger=False,
            accelerator=self.accelerator,
            devices=1,
        )

    def build_model(self, realization):
        """
        Build the TFT model and NeuralForecast wrapper.
        """

        self.tft_model = self._create_tft_model()

        self.model = NeuralForecast(
            models=[self.tft_model],
            freq=self.freq,
        )

    def fit(
            self,
            train_data,
            validation_data=None,
    ):
        """
        Train TFT using chronological train and validation data.
        """

        if (
                validation_data is None
                and self.early_stop_patience_steps > 0
        ):
            raise ValueError(
                "validation_data is required when early stopping "
                "is enabled."
            )

        if self.model is None:
            self.tft_model = self._create_tft_model()

            self.model = NeuralForecast(
                models=[self.tft_model],
                freq=self.freq,
            )

        train_df = self._prepare_dataframe(
            train_data
        )

        if validation_data is None:
            self.model.fit(
                df=train_df,
                val_size=0,
                verbose=self.verbose > 0,
            )

        else:
            validation_df = self._prepare_dataframe(
                validation_data
            )

            self.model.fit(
                df=train_df,
                val_df=validation_df,
                verbose=self.verbose > 0,
            )

        # NeuralForecast does not return a Keras-style history.
        return {}

    def predict(
            self,
            split_data,
    ):
        """
        Predict one forecast horizon.

        This method forecasts only the first ``h`` rows of the
        supplied future split. Rolling validation and test
        prediction are handled by ``_rolling_predict``.
        """

        future_df = self._prepare_dataframe(
            split_data
        )

        future_df = future_df.iloc[
                    :self.h
                    ].copy()

        future_columns = [
            "unique_id",
            "ds",
        ]

        if self.futr_exog_list is not None:
            future_columns.extend(
                self.futr_exog_list
            )

        predictions_df = self.model.predict(
            futr_df=future_df[future_columns],
            verbose=False,
        )

        predictions = predictions_df[
            self.model_name_
        ].to_numpy()

        return predictions.reshape(1, -1)

    def _rolling_predict(
            self,
            history_data,
            evaluation_data,
    ):
        """
        Produce rolling forecasts using the already-fitted model.

        No model fitting or weight updates happen here.
        """

        if self.model is None:
            raise RuntimeError(
                "The model must be fitted before prediction."
            )

        if len(evaluation_data) < self.h:
            raise ValueError(
                "Evaluation data must contain at least "
                f"{self.h} rows."
            )

        future_columns = [
            "unique_id",
            "ds",
        ]

        if self.futr_exog_list is not None:
            future_columns.extend(
                self.futr_exog_list
            )

        y_true = []
        y_pred = []

        final_start = len(evaluation_data) - self.h

        for start in range(
                0,
                final_start + 1,
                self.h,
        ):
            # At this forecast origin, only observations before
            # `start` are available as historical context.
            current_history = pd.concat(
                [
                    history_data,
                    evaluation_data.iloc[:start],
                ],
                ignore_index=True,
            )

            future_window = evaluation_data.iloc[
                            start:start + self.h
                            ]

            history_df = self._prepare_dataframe(
                current_history
            )

            future_df = self._prepare_dataframe(
                future_window
            )

            predictions_df = self.model.predict(
                df=history_df,
                futr_df=future_df[future_columns],
                verbose=False,
            )

            y_true.append(
                future_df["y"].to_numpy()
            )

            y_pred.append(
                predictions_df[
                    self.model_name_
                ].to_numpy()
            )

        return (
            np.stack(y_true),
            np.stack(y_pred),
        )

    def run_validation(self, realization):

        train_data = realization["train"]
        validation_data = realization["validation"]

        self.model = None
        self.tft_model = None

        training_history = self.fit(
            train_data=train_data,
            validation_data=validation_data,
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
        Train TFT once and evaluate the same fitted model on
        validation and test data.

        The validation split is used for early stopping during
        training and is also evaluated after training for
        consistency with other forecasters.
        """

        train_data = realization["train"]
        validation_data = realization["validation"]
        test_data = realization["test"]

        # -----------------------------------------------------
        # One and only model fit
        # -----------------------------------------------------
        # Reset any model from a previous realization.
        self.model = None
        self.tft_model = None

        train_tracker = EmissionsTracker(
            save_to_file=False,
            log_level="critical",
        )
        train_tracker.start()

        training_history = self.fit(
            train_data=train_data,
            validation_data=validation_data,
        )
        train_tracker.stop()

        # -----------------------------------------------------
        # Validation evaluation — no retraining
        # -----------------------------------------------------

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

        # -----------------------------------------------------
        # Test evaluation — same model, no retraining
        # -----------------------------------------------------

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

        test_metrics_inv = self.evaluate(
            y_true=y_test,
            y_pred=test_predictions,
            energy_scaler=realization[
                "energy_scaler"
            ],
        )


        (
            y_train,
            train_predictions,
        ) = self._rolling_predict(
            history_data=(train_data.iloc[:self.input_size].copy()).reset_index(drop=True),
            evaluation_data=(train_data.iloc[self.input_size:].copy()).reset_index(drop=True),
        )

        train_metrics = self.evaluate(
            y_true=y_train,
            y_pred=train_predictions,
        )

        return {
            "model": self.model,
            "training_history": training_history,
            "validation": {
                "metrics": validation_metrics,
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
            "train": {
                "metrics": train_metrics,
            },

            "energy_consumed": round(train_tracker.final_emissions_data.energy_consumed * 1000, 8),
            "time_spent": round(train_tracker.final_emissions_data.duration, 8),
        }


class AutoformerForecaster(BaseForecaster):
    """
    NeuralForecast Autoformer forecaster.

    The forecaster receives one realization containing chronological
    pandas DataFrames.

    Expected realization structure
    ------------------------------
    {
        "train": train_df,
        "validation": validation_df,
        "test": test_df,
    }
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
        decoder_input_size_multiplier=0.5,
        hidden_size=128,
        dropout=0.05,
        factor=3,
        n_head=4,
        conv_hidden_size=32,
        activation="relu",
        encoder_layers=2,
        decoder_layers=1,
        moving_avg_window=25,
        learning_rate=0.0001,
        loss="mse",
        max_steps=500,
        num_lr_decays=-1,
        early_stop_patience_steps=5,
        val_check_steps=50,
        batch_size=32,
        valid_batch_size=None,
        windows_batch_size=1024,
        inference_windows_batch_size=1024,
        scaler_type="identity",
        random_seed=None,
        verbose=0,
        enable_progress_bar=False,
        accelerator=("gpu" if torch.cuda.is_available() else "cpu")
    ):
        super().__init__()

        if hidden_size % n_head != 0:
            raise ValueError(
                "hidden_size must be divisible by n_head."
            )

        if moving_avg_window < 1:
            raise ValueError(
                "moving_avg_window must be positive."
            )

        if moving_avg_window % 2 == 0:
            raise ValueError(
                "moving_avg_window must be an odd integer."
            )

        self.h = h
        self.input_size = input_size

        self.signal_column = signal_column
        self.timestamp_column = timestamp_column
        self.freq = freq

        self.hist_exog_list = hist_exog_list
        self.futr_exog_list = futr_exog_list

        self.decoder_input_size_multiplier = (
            decoder_input_size_multiplier
        )

        self.hidden_size = hidden_size
        self.dropout = dropout
        self.factor = factor
        self.n_head = n_head
        self.conv_hidden_size = conv_hidden_size
        self.activation = activation
        self.encoder_layers = encoder_layers
        self.decoder_layers = decoder_layers
        self.moving_avg_window = moving_avg_window

        self.learning_rate = learning_rate
        self.loss = loss
        self.max_steps = max_steps
        self.num_lr_decays = num_lr_decays

        self.early_stop_patience_steps = (
            early_stop_patience_steps
        )

        self.val_check_steps = val_check_steps

        self.batch_size = batch_size
        self.valid_batch_size = valid_batch_size
        self.windows_batch_size = windows_batch_size

        self.inference_windows_batch_size = (
            inference_windows_batch_size
        )

        self.scaler_type = scaler_type
        self.random_seed = random_seed
        self.verbose = verbose
        self.enable_progress_bar = enable_progress_bar

        self.model_name_ = "Autoformer"

        self.model = None
        self.autoformer_model = None
        self.accelerator = accelerator

    def _get_loss(self):
        """
        Convert the loss name to a NeuralForecast loss object.
        """

        if self.loss == "mse":
            return MSE()

        if self.loss == "mae":
            return MAE()

        return self.loss

    def _prepare_dataframe(
        self,
        data,
        unique_id="series_0",
    ):
        """
        Convert one chronological split to NeuralForecast format.

        NeuralForecast expects:

        - unique_id
        - ds
        - y
        - exogenous feature columns
        """

        df = data.copy()

        timestamps = pd.to_datetime(
            df[self.timestamp_column]
        )

        df = df.drop(
            columns=[self.timestamp_column]
        )

        df = df.reset_index(drop=True)

        df = df.rename(
            columns={
                self.signal_column: "y",
            }
        )

        df.insert(
            0,
            "ds",
            timestamps.to_numpy(),
        )

        df.insert(
            0,
            "unique_id",
            unique_id,
        )

        return df

    def _create_autoformer_model(self):
        """
        Create the NeuralForecast Autoformer model.
        """

        random_seed = (
            1
            if self.random_seed is None
            else self.random_seed
        )

        return Autoformer(
            h=self.h,
            input_size=self.input_size,
            hist_exog_list=self.hist_exog_list,
            futr_exog_list=self.futr_exog_list,
            decoder_input_size_multiplier=(
                self.decoder_input_size_multiplier
            ),
            hidden_size=self.hidden_size,
            dropout=self.dropout,
            factor=self.factor,
            n_head=self.n_head,
            conv_hidden_size=self.conv_hidden_size,
            activation=self.activation,
            encoder_layers=self.encoder_layers,
            decoder_layers=self.decoder_layers,

            # NeuralForecast uses this exact capitalization.
            MovingAvg_window=self.moving_avg_window,

            loss=self._get_loss(),
            max_steps=self.max_steps,
            learning_rate=self.learning_rate,
            num_lr_decays=self.num_lr_decays,
            early_stop_patience_steps=(
                self.early_stop_patience_steps
            ),
            val_check_steps=self.val_check_steps,
            batch_size=self.batch_size,
            valid_batch_size=self.valid_batch_size,
            windows_batch_size=(
                self.windows_batch_size
            ),
            inference_windows_batch_size=(
                self.inference_windows_batch_size
            ),
            scaler_type=self.scaler_type,
            random_seed=random_seed,
            alias=self.model_name_,
            enable_progress_bar=self.enable_progress_bar,
            logger=False,
            accelerator=self.accelerator,
            devices=1,
        )

    def build_model(self, realization):
        """
        Build the Autoformer model and NeuralForecast wrapper.
        """

        self.autoformer_model = (
            self._create_autoformer_model()
        )

        self.model = NeuralForecast(
            models=[self.autoformer_model],
            freq=self.freq,
        )

    def fit(
        self,
        train_data,
        validation_data=None,
    ):
        """
        Train Autoformer using chronological train and validation data.
        """

        if (
            validation_data is None
            and self.early_stop_patience_steps > 0
        ):
            raise ValueError(
                "validation_data is required when early stopping "
                "is enabled."
            )

        if self.model is None:
            self.autoformer_model = (
                self._create_autoformer_model()
            )

            self.model = NeuralForecast(
                models=[self.autoformer_model],
                freq=self.freq,
            )

        train_df = self._prepare_dataframe(
            train_data
        )

        if validation_data is None:
            self.model.fit(
                df=train_df,
                val_size=0,
                verbose=self.verbose > 0,
            )

        else:
            validation_df = self._prepare_dataframe(
                validation_data
            )

            self.model.fit(
                df=train_df,
                val_df=validation_df,
                verbose=self.verbose > 0,
            )

        return {}

    def predict(
        self,
        split_data,
    ):
        """
        Predict one forecast horizon.

        Rolling validation and test prediction are handled by
        ``_rolling_predict``.
        """

        if self.model is None:
            raise RuntimeError(
                "The model must be fitted before prediction."
            )

        future_df = self._prepare_dataframe(
            split_data
        )

        future_df = future_df.iloc[
            :self.h
        ].copy()

        future_columns = [
            "unique_id",
            "ds",
        ]

        if self.futr_exog_list is not None:
            future_columns.extend(
                self.futr_exog_list
            )

        predictions_df = self.model.predict(
            futr_df=future_df[future_columns],
            verbose=False,
        )

        predictions = predictions_df[
            self.model_name_
        ].to_numpy()

        return predictions.reshape(1, -1)

    def _rolling_predict(
        self,
        history_data,
        evaluation_data,
    ):
        """
        Produce non-overlapping rolling forecasts.

        The fitted model is reused without weight updates.
        """

        if self.model is None:
            raise RuntimeError(
                "The model must be fitted before prediction."
            )

        if len(evaluation_data) < self.h:
            raise ValueError(
                "Evaluation data must contain at least "
                f"{self.h} rows."
            )

        future_columns = [
            "unique_id",
            "ds",
        ]

        if self.futr_exog_list is not None:
            future_columns.extend(
                self.futr_exog_list
            )

        y_true = []
        y_pred = []

        final_start = (
            len(evaluation_data) - self.h
        )

        for start in range(
            0,
            final_start + 1,
            self.h,
        ):
            current_history = pd.concat(
                [
                    history_data,
                    evaluation_data.iloc[:start],
                ],
                ignore_index=True,
            )

            future_window = evaluation_data.iloc[
                start:start + self.h
            ]

            history_df = self._prepare_dataframe(
                current_history
            )

            future_df = self._prepare_dataframe(
                future_window
            )

            predictions_df = self.model.predict(
                df=history_df,
                futr_df=future_df[future_columns],
                verbose=False,
            )

            y_true.append(
                future_df["y"].to_numpy()
            )

            y_pred.append(
                predictions_df[
                    self.model_name_
                ].to_numpy()
            )

        return (
            np.stack(y_true),
            np.stack(y_pred),
        )

    def run_validation(self, realization):
        """
        Fit once and evaluate the validation split.

        Intended for Optuna trials.
        """

        train_data = realization["train"]
        validation_data = realization["validation"]

        self.model = None
        self.autoformer_model = None

        training_history = self.fit(
            train_data=train_data,
            validation_data=validation_data,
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
        Fit once and evaluate validation and test data.

        Validation is used during training for early stopping.
        Validation and test predictions use the same fitted weights.
        """

        train_data = realization["train"]
        validation_data = realization["validation"]
        test_data = realization["test"]

        self.model = None
        self.autoformer_model = None

        train_tracker = EmissionsTracker(
            save_to_file=False,
            log_level="critical",
        )
        train_tracker.start()

        training_history = self.fit(
            train_data=train_data,
            validation_data=validation_data,
        )
        train_tracker.stop()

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

        test_metrics_inv = self.evaluate(
            y_true=y_test,
            y_pred=test_predictions,
            energy_scaler=realization[
                "energy_scaler"
            ],
        )

        (
            y_train,
            train_predictions,
        ) = self._rolling_predict(
            history_data=(train_data.iloc[:self.input_size].copy()).reset_index(drop=True),
            evaluation_data=(train_data.iloc[self.input_size:].copy()).reset_index(drop=True),
        )

        train_metrics = self.evaluate(
            y_true=y_train,
            y_pred=train_predictions,
        )

        return {
            "model": self.model,
            "training_history": training_history,
            "validation": {
                "metrics": validation_metrics,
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
            "train": {
                "metrics": train_metrics,
            },

            "energy_consumed": round(train_tracker.final_emissions_data.energy_consumed * 1000, 8),
            "time_spent": round(train_tracker.final_emissions_data.duration, 8),

        }
