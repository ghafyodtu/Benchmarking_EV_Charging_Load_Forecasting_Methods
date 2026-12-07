import numpy as np
import pandas as pd
from codecarbon import EmissionsTracker
from forecasters import BaseForecaster
from neuralforecast import NeuralForecast
from neuralforecast.losses.pytorch import MAE, MSE
from neuralforecast.models import TiDE, NHITS
import torch


class TiDEForecaster(BaseForecaster):
    """
    NeuralForecast TiDE forecaster.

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
        hidden_size=512,
        decoder_output_dim=32,
        temporal_decoder_dim=128,
        dropout=0.3,
        layernorm=True,
        num_encoder_layers=1,
        num_decoder_layers=1,
        temporal_width=4,
        exclude_insample_y=False,
        learning_rate=0.001,
        loss="mse",
        max_steps=1000,
        num_lr_decays=-1,
        early_stop_patience_steps=10,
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

        if hidden_size < 1:
            raise ValueError(
                "hidden_size must be positive."
            )

        if decoder_output_dim < 1:
            raise ValueError(
                "decoder_output_dim must be positive."
            )

        if temporal_decoder_dim < 1:
            raise ValueError(
                "temporal_decoder_dim must be positive."
            )

        if temporal_width < 1:
            raise ValueError(
                "temporal_width must be positive."
            )

        if not 0 <= dropout < 1:
            raise ValueError(
                "dropout must satisfy 0 <= dropout < 1."
            )

        self.h = h
        self.input_size = input_size

        self.signal_column = signal_column
        self.timestamp_column = timestamp_column
        self.freq = freq

        self.hist_exog_list = hist_exog_list
        self.futr_exog_list = futr_exog_list

        self.hidden_size = hidden_size
        self.decoder_output_dim = decoder_output_dim
        self.temporal_decoder_dim = temporal_decoder_dim
        self.dropout = dropout
        self.layernorm = layernorm
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.temporal_width = temporal_width
        self.exclude_insample_y = exclude_insample_y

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

        self.model_name_ = "TiDE"

        self.model = None
        self.tide_model = None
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

    def _create_tide_model(self):
        """
        Create the NeuralForecast TiDE model.
        """

        random_seed = (
            1
            if self.random_seed is None
            else self.random_seed
        )

        return TiDE(
            h=self.h,
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            decoder_output_dim=(
                self.decoder_output_dim
            ),
            temporal_decoder_dim=(
                self.temporal_decoder_dim
            ),
            dropout=self.dropout,
            layernorm=self.layernorm,
            num_encoder_layers=(
                self.num_encoder_layers
            ),
            num_decoder_layers=(
                self.num_decoder_layers
            ),
            temporal_width=self.temporal_width,
            hist_exog_list=self.hist_exog_list,
            futr_exog_list=self.futr_exog_list,
            exclude_insample_y=(
                self.exclude_insample_y
            ),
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
            enable_progress_bar=(
                self.enable_progress_bar
            ),
            logger=False,
            accelerator=self.accelerator,
            devices=1,
        )

    def build_model(self, realization):
        """
        Build the TiDE model and NeuralForecast wrapper.
        """

        self.tide_model = self._create_tide_model()

        self.model = NeuralForecast(
            models=[self.tide_model],
            freq=self.freq,
        )

    def fit(
        self,
        train_data,
        validation_data=None,
    ):
        """
        Train TiDE using chronological train and validation data.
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
            self.tide_model = (
                self._create_tide_model()
            )

            self.model = NeuralForecast(
                models=[self.tide_model],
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
        self.tide_model = None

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
        self.tide_model = None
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


class NHITSForecaster(BaseForecaster):
    """
    NeuralForecast NHITS forecaster.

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
        exclude_insample_y=False,
        stack_types=("identity", "identity", "identity"),
        n_blocks=(1, 1, 1),
        mlp_units=(
            (512, 512),
            (512, 512),
            (512, 512),
        ),
        n_pool_kernel_size=(2, 2, 1),
        n_freq_downsample=(4, 2, 1),
        pooling_mode="MaxPool1d",
        interpolation_mode="linear",
        dropout_prob_theta=0.0,
        activation="ReLU",
        learning_rate=0.001,
        loss="mse",
        max_steps=1000,
        num_lr_decays=-1,
        early_stop_patience_steps=10,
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

        number_of_stacks = len(stack_types)

        if number_of_stacks == 0:
            raise ValueError(
                "At least one NHITS stack is required."
            )

        if not (
            len(n_blocks)
            == len(n_pool_kernel_size)
            == len(n_freq_downsample)
            == number_of_stacks
        ):
            raise ValueError(
                "stack_types, n_blocks, n_pool_kernel_size, "
                "and n_freq_downsample must have equal lengths."
            )

        if any(
            stack_type != "identity"
            for stack_type in stack_types
        ):
            raise ValueError(
                "NHITS currently supports only identity stacks."
            )

        if any(value < 1 for value in n_blocks):
            raise ValueError(
                "Every n_blocks value must be positive."
            )

        if any(
            value < 1
            for value in n_pool_kernel_size
        ):
            raise ValueError(
                "Pooling kernel sizes must be positive."
            )

        if any(
            value < 1
            for value in n_freq_downsample
        ):
            raise ValueError(
                "Frequency downsample values must be positive."
            )

        if pooling_mode not in {
            "MaxPool1d",
            "AvgPool1d",
        }:
            raise ValueError(
                "pooling_mode must be 'MaxPool1d' "
                "or 'AvgPool1d'."
            )

        if interpolation_mode not in {
            "linear",
            "nearest",
            "cubic",
        }:
            raise ValueError(
                "Unsupported interpolation_mode."
            )

        if not 0 <= dropout_prob_theta < 1:
            raise ValueError(
                "dropout_prob_theta must satisfy "
                "0 <= dropout_prob_theta < 1."
            )

        if not mlp_units:
            raise ValueError(
                "mlp_units cannot be empty."
            )

        for layer in mlp_units:
            if (
                len(layer) != 2
                or layer[0] < 1
                or layer[1] < 1
            ):
                raise ValueError(
                    "Each mlp_units entry must contain "
                    "two positive integers."
                )

        self.h = h
        self.input_size = input_size

        self.signal_column = signal_column
        self.timestamp_column = timestamp_column
        self.freq = freq

        self.hist_exog_list = hist_exog_list
        self.futr_exog_list = futr_exog_list

        self.exclude_insample_y = (
            exclude_insample_y
        )

        self.stack_types = list(stack_types)
        self.n_blocks = list(n_blocks)

        self.mlp_units = [
            list(layer)
            for layer in mlp_units
        ]

        self.n_pool_kernel_size = list(
            n_pool_kernel_size
        )

        self.n_freq_downsample = list(
            n_freq_downsample
        )

        self.pooling_mode = pooling_mode
        self.interpolation_mode = (
            interpolation_mode
        )

        self.dropout_prob_theta = (
            dropout_prob_theta
        )

        self.activation = activation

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
        self.enable_progress_bar = (
            enable_progress_bar
        )

        self.model_name_ = "NHITS"

        self.model = None
        self.nhits_model = None
        self.accelerator = accelerator

    def _get_loss(self):
        """
        Convert the configured loss to a NeuralForecast loss.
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
        Convert one split to NeuralForecast format.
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

    def _create_nhits_model(self):
        """
        Create the NeuralForecast NHITS model.
        """

        random_seed = (
            1
            if self.random_seed is None
            else self.random_seed
        )

        return NHITS(
            h=self.h,
            input_size=self.input_size,
            hist_exog_list=self.hist_exog_list,
            futr_exog_list=self.futr_exog_list,
            exclude_insample_y=(
                self.exclude_insample_y
            ),
            stack_types=self.stack_types,
            n_blocks=self.n_blocks,
            mlp_units=self.mlp_units,
            n_pool_kernel_size=(
                self.n_pool_kernel_size
            ),
            n_freq_downsample=(
                self.n_freq_downsample
            ),
            pooling_mode=self.pooling_mode,
            interpolation_mode=(
                self.interpolation_mode
            ),
            dropout_prob_theta=(
                self.dropout_prob_theta
            ),
            activation=self.activation,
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
            enable_progress_bar=(
                self.enable_progress_bar
            ),
            logger=False,
            accelerator=self.accelerator,
            devices=1
        )

    def build_model(self, realization):
        """
        Build NHITS and the NeuralForecast wrapper.
        """

        self.nhits_model = (
            self._create_nhits_model()
        )

        self.model = NeuralForecast(
            models=[self.nhits_model],
            freq=self.freq,
        )

    def fit(
        self,
        train_data,
        validation_data=None,
    ):
        """
        Train NHITS once.
        """

        if (
            validation_data is None
            and self.early_stop_patience_steps > 0
        ):
            raise ValueError(
                "validation_data is required when "
                "early stopping is enabled."
            )

        if self.model is None:
            self.nhits_model = (
                self._create_nhits_model()
            )

            self.model = NeuralForecast(
                models=[self.nhits_model],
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
            validation_df = (
                self._prepare_dataframe(
                    validation_data
                )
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
        Predict the first complete forecast horizon.
        """

        if self.model is None:
            raise RuntimeError(
                "The model must be fitted before "
                "prediction."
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
                "The model must be fitted before "
                "prediction."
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
        Fit once and evaluate validation.

        Intended for Optuna trials.
        """

        train_data = realization["train"]
        validation_data = (
            realization["validation"]
        )

        self.model = None
        self.nhits_model = None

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
        Fit once and evaluate train, validation and test data.
        """

        train_data = realization["train"]
        validation_data = (
            realization["validation"]
        )
        test_data = realization["test"]

        self.model = None
        self.nhits_model = None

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
