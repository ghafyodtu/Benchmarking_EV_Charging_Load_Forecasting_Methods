from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
import tensorflow as tf
from tcn import TCN
from xgboost import XGBRegressor
from tensorflow.keras import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam
from codecarbon import EmissionsTracker
from sklearn.linear_model import Ridge
import time


class BaseForecaster(ABC):
    """
    Base class for forecasting models.

    Subclasses must implement model construction, fitting, and prediction.
    The common `run` method coordinates the complete forecasting workflow
    for one realization.
    """

    def __init__(self, **model_parameters):
        """
        Initialize the forecaster.

        Parameters
        ----------
        **model_parameters
            Model-specific configuration parameters.
        """
        self.model_parameters = model_parameters
        self.model = None

    @abstractmethod
    def build_model(self, realization):
        """
        Build the forecasting model.

        Parameters
        ----------
        realization : dict
            Dictionary containing the train, validation, and test splits.
        """
        raise NotImplementedError

    @abstractmethod
    def fit(self, train_data, validation_data=None):
        """
        Fit the forecasting model.

        Parameters
        ----------
        train_data : dict
            Training split containing X, y, and associated metadata.

        validation_data : dict, optional
            Validation split used during model training.
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, split_data):
        """
        Generate forecasts for one split.

        Parameters
        ----------
        split_data : dict
            Split containing the input sequences and associated metadata.

        Returns
        -------
        ndarray
            Predicted target sequences.
        """
        raise NotImplementedError

    def evaluate(
            self,
            y_true,
            y_pred,
            energy_scaler=None,
    ):
        """
        Calculate forecasting metrics.

        If ``energy_scaler`` is provided, observed and predicted
        values are first transformed back to the original energy scale.
        """

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        if y_true.shape != y_pred.shape:
            raise ValueError(
                "y_true and y_pred must have identical shapes. "
                f"Received {y_true.shape} and {y_pred.shape}."
            )

        # --------------------------------------------------
        # Return energy values to original scale
        # --------------------------------------------------

        if energy_scaler is not None:
            mean = energy_scaler["mean"]
            std = energy_scaler["std"]

            y_true = (
                    y_true * std
                    + mean
            )

            y_pred = (
                    y_pred * std
                    + mean
            )

        # --------------------------------------------------
        # Standard metrics
        # --------------------------------------------------

        error = y_true - y_pred

        mae = np.mean(np.abs(error))
        mse = np.mean(np.square(error))
        rmse = np.sqrt(mse)

        # --------------------------------------------------
        # Peak errors
        # --------------------------------------------------

        true_peak_indices = np.argmax(
            y_true,
            axis=1,
        )

        predicted_peak_indices = np.argmax(
            y_pred,
            axis=1,
        )

        true_peak_values = np.max(
            y_true,
            axis=1,
        )

        predicted_peak_values = np.max(
            y_pred,
            axis=1,
        )

        true_min_values = np.min(
            y_true,
            axis=1,
        )

        values_above_minimum = np.sum(
            y_true > true_min_values[:, None],
            axis=1,
        )

        valid_peak_mask = (
                values_above_minimum >= 2
        )

        if np.any(valid_peak_mask):

            pte = np.abs(
                true_peak_indices[valid_peak_mask]
                - predicted_peak_indices[valid_peak_mask]
            )
            pte = np.minimum(pte, 24 - pte)
            pte = np.mean(pte)

            # Peak Magnitude Error
            pme = np.abs(
                true_peak_values[valid_peak_mask]
                - predicted_peak_values[valid_peak_mask]
            )

            pme = np.mean(pme)

            # Critical Peak Error
            cpe = np.abs(
                true_peak_values[valid_peak_mask]
                - y_pred[
                    np.arange(len(y_true))[valid_peak_mask],
                    true_peak_indices[valid_peak_mask]
                ]
            )

            cpe = np.mean(cpe)



        else:
            pte = np.nan

            pme = np.nan

            cpe = np.nan


        return {
            "mae": round(float(mae), 3),
            "mse": round(float(mse), 3),
            "rmse": round(float(rmse), 3),
            "pte": (
                round(float(pte), 3)
                if not np.isnan(pte)
                else np.nan
            ),
            "pme": (
                round(float(pme), 3)
                if not np.isnan(pme)
                else np.nan
            ),
            "cpe":(
                round(float(cpe), 3)
                if not np.isnan(cpe)
                else np.nan
            ),
        }

    def run(self, realization):
        """
        Run the complete forecasting workflow for one realization.

        Parameters
        ----------
        realization : dict
            Dictionary containing train, validation, and test splits.

        Returns
        -------
        dict
            Model, forecasts, evaluation metrics, and relevant metadata.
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
            validation_data=validation_data,
        )
        train_tracker.stop()
        validation_predictions = self.predict(validation_data)
        inference_tracker = EmissionsTracker(
            save_to_file=False,
            log_level="critical",
            measure_power_secs=1,
        )

        inference_tracker.start()

        test_predictions = self.predict(test_data)

        inference_tracker.stop()
        train_predictions = self.predict(train_data)

        validation_metrics = self.evaluate(
            y_true=validation_data["y"],
            y_pred=validation_predictions,
        )

        test_metrics = self.evaluate(
            y_true=test_data["y"],
            y_pred=test_predictions,
        )

        if "energy_scaler" not in realization:
            raise KeyError(
                "Realization does not contain 'energy_scaler'."
            )

        test_metrics_inv = self.evaluate(
            y_true=test_data["y"],
            y_pred=test_predictions,
            energy_scaler=realization["energy_scaler"]
        )

        train_metrics = self.evaluate(
            y_true=train_data["y"],
            y_pred=train_predictions,
        )

        training_history = {
            key: [round(float(value), 3) for value in values]
            for key, values in training_history.items()
        }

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
                    / len(test_data["y"]), 8
                ),
            },

            "preds": {
                "y_true": np.asarray(test_data["y"], dtype=np.float64).round(3).tolist(),
                "y_pred": np.asarray(test_predictions, dtype=np.float64).round(3).tolist(),
            },

            "train": {

                "metrics": train_metrics,
            },
            "energy_consumed": round(train_tracker.final_emissions_data.energy_consumed * 1000, 8),
            "time_spent": round(train_tracker.final_emissions_data.duration, 8),
        }

    def run_validation(self, realization):
        train_data = realization["train"]
        validation_data = realization["validation"]

        self.build_model(realization)

        training_history = self.fit(
            train_data=train_data,
            validation_data=validation_data,
        )

        predictions = self.predict(validation_data)

        validation_metrics = self.evaluate(
            validation_data["y"],
            predictions,
        )

        return {
            "training_history": training_history,
            "validation": {
                "metrics": validation_metrics,
            },
        }


class LSTMForecaster(BaseForecaster):
    """
    TensorFlow LSTM forecaster for multi-step forecasting.
    """

    def __init__(
            self,
            lstm_units=64,
            lstm_layers = 1,
            dense_units=32,
            dropout_rate=0.0,
            learning_rate=0.001,
            loss="mse",
            epochs=50,
            batch_size=32,
            patience=5,
            verbose=1,
            shuffle=True,
            random_seed=None,
    ):
        super().__init__()

        self.lstm_units = lstm_units
        self.lstm_layers = lstm_layers
        self.dense_units = dense_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.loss = loss
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.verbose = verbose
        self.shuffle = shuffle
        self.random_seed = random_seed
        self.model_name_ = "LSTM"
        self.input_shape = None
        self.forecast_horizon = None

    def build_model(self, realization):

        self.model = None

        train_data = realization["train"]

        X_train = train_data["X"]
        y_train = train_data["y"]

        if self.random_seed is not None:
            tf.keras.utils.set_random_seed(
                self.random_seed
            )

        self.input_shape = X_train.shape[1:]
        self.forecast_horizon = y_train.shape[1]

        layers = [
            tf.keras.layers.Input(
                shape=self.input_shape
            )
        ]

        # --------------------------------------------------
        # LSTM layers
        # --------------------------------------------------

        for layer_index in range(
                self.lstm_layers
        ):

            # Every LSTM except the last must return the
            # complete sequence so the next LSTM can consume it.
            return_sequences = (
                    layer_index
                    < self.lstm_layers - 1
            )

            layers.append(
                tf.keras.layers.LSTM(
                    units=self.lstm_units,
                    dropout=self.dropout_rate,
                    return_sequences=return_sequences,
                )
            )

        # --------------------------------------------------
        # Dense layer
        # --------------------------------------------------

        if self.dense_units is not None:

            layers.append(
                tf.keras.layers.Dense(
                    self.dense_units,
                    activation="relu",
                )
            )

        # --------------------------------------------------
        # Forecast output
        # --------------------------------------------------

        layers.append(
            tf.keras.layers.Dense(
                self.forecast_horizon,
                activation="linear",
            )
        )

        self.model = tf.keras.Sequential(
            layers
        )

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=self.learning_rate
            ),
            loss=self.loss,
            metrics=["mae"],
        )

    def fit(
            self,
            train_data,
            validation_data=None,
    ):
        """
        Train the LSTM model.
        """

        validation_tuple = None

        if validation_data is not None:
            validation_tuple = (
                validation_data["X"],
                validation_data["y"],
            )

        callbacks = []

        if (
                validation_tuple is not None
                and self.patience is not None
        ):
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=self.patience,
                    restore_best_weights=True,
                )
            )

        history = self.model.fit(
            train_data["X"],
            train_data["y"],
            validation_data=validation_tuple,
            epochs=self.epochs,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            callbacks=callbacks,
            verbose=self.verbose,
        )

        return history.history

    def predict(
            self,
            split_data,
    ):
        """
        Predict one split.
        """

        predictions = self.model.predict(
            split_data["X"],
            batch_size=self.batch_size,
            verbose=0,
        )

        return predictions


class TCNForecaster(BaseForecaster):
    """
    TensorFlow TCN forecaster for multi-step forecasting.
    """

    def __init__(
            self,
            nb_filters=64,
            dense_units=24,
            kernel_size=3,
            nb_stacks=1,
            dilations=(1, 2, 4, 8, 16, 32),
            dropout_rate=0.0,
            learning_rate=0.001,
            loss="mse",
            epochs=50,
            batch_size=32,
            patience=5,
            verbose=1,
            shuffle=True,
            random_seed=None,
    ):
        super().__init__()

        self.nb_filters = nb_filters
        self.dense_units = dense_units
        self.kernel_size = kernel_size
        self.nb_stacks = nb_stacks
        self.dilations = tuple(dilations)
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.loss = loss
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.verbose = verbose
        self.shuffle = shuffle
        self.random_seed = random_seed
        self.model_name_ = "TCN"
        self.input_shape = None
        self.forecast_horizon = None

    def build_model(self, realization):
        """
        Build the TensorFlow TCN model.
        """
        self.model = None
        train_data = realization["train"]
        X_train = train_data["X"]
        y_train = train_data["y"]

        if self.random_seed is not None:
            tf.keras.utils.set_random_seed(self.random_seed)

        self.input_shape = X_train.shape[1:]
        self.forecast_horizon = y_train.shape[1]

        layers = [
            tf.keras.layers.Input(shape=self.input_shape),
            TCN(
                nb_filters=self.nb_filters,
                kernel_size=self.kernel_size,
                nb_stacks=self.nb_stacks,
                dilations=self.dilations,
                padding="causal",
                use_skip_connections=True,
                dropout_rate=self.dropout_rate,
                return_sequences=False,
                activation="relu",
                kernel_initializer="he_normal",
            ),
        ]

        if self.dense_units is not None:
            layers.append(
                tf.keras.layers.Dense(
                    self.dense_units,
                    activation="relu",
                )
            )

        layers.append(
            tf.keras.layers.Dense(
                self.forecast_horizon,
                activation="linear",
            )
        )

        self.model = tf.keras.Sequential(layers)

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=self.learning_rate
            ),
            loss=self.loss,
            metrics=["mae"],
        )

    def fit(
            self,
            train_data,
            validation_data=None,
    ):
        """
        Train the TCN model.
        """

        validation_tuple = None

        if validation_data is not None:
            validation_tuple = (
                validation_data["X"],
                validation_data["y"],
            )

        callbacks = []

        if (
                validation_tuple is not None
                and self.patience is not None
        ):
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=self.patience,
                    restore_best_weights=True,
                )
            )

        history = self.model.fit(
            train_data["X"],
            train_data["y"],
            validation_data=validation_tuple,
            epochs=self.epochs,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            callbacks=callbacks,
            verbose=self.verbose,
        )
        return history.history

    def predict(
            self,
            split_data,
    ):
        """
        Predict one split.
        """
        predictions = self.model.predict(
            split_data["X"],
            batch_size=self.batch_size,
            verbose=0,
        )
        return predictions


class GRUForecaster(BaseForecaster):
    """
    TensorFlow GRU forecaster for multi-step forecasting.
    """

    def __init__(
            self,
            gru_units=64,
            gru_layers=1,
            dense_units=32,
            dropout_rate=0.0,
            learning_rate=0.001,
            loss="mse",
            epochs=50,
            batch_size=32,
            patience=5,
            verbose=1,
            shuffle=True,
            random_seed=None,
    ):
        super().__init__()

        self.gru_units = gru_units
        self.gru_layers = gru_layers
        self.dense_units = dense_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.loss = loss
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.verbose = verbose
        self.shuffle = shuffle
        self.random_seed = random_seed
        self.model_name_ = "GRU"
        self.input_shape = None
        self.forecast_horizon = None

    def build_model(self, realization):

        self.model = None

        train_data = realization["train"]

        X_train = train_data["X"]
        y_train = train_data["y"]

        if self.random_seed is not None:
            tf.keras.utils.set_random_seed(
                self.random_seed
            )

        self.input_shape = X_train.shape[1:]
        self.forecast_horizon = y_train.shape[1]

        layers = [
            tf.keras.layers.Input(
                shape=self.input_shape
            )
        ]

        # --------------------------------------------------
        # GRU layers
        # --------------------------------------------------

        for layer_index in range(
                self.gru_layers
        ):

            return_sequences = (
                    layer_index
                    < self.gru_layers - 1
            )

            layers.append(
                tf.keras.layers.GRU(
                    units=self.gru_units,
                    dropout=self.dropout_rate,
                    return_sequences=return_sequences,
                )
            )

        # --------------------------------------------------
        # Dense layer
        # --------------------------------------------------

        if self.dense_units is not None:

            layers.append(
                tf.keras.layers.Dense(
                    self.dense_units,
                    activation="relu",
                )
            )

        # --------------------------------------------------
        # Forecast output
        # --------------------------------------------------

        layers.append(
            tf.keras.layers.Dense(
                self.forecast_horizon,
                activation="linear",
            )
        )

        self.model = tf.keras.Sequential(
            layers
        )

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=self.learning_rate
            ),
            loss=self.loss,
            metrics=["mae"],
        )

    def fit(
            self,
            train_data,
            validation_data=None,
    ):
        """
        Train the GRU model.
        """

        validation_tuple = None

        if validation_data is not None:
            validation_tuple = (
                validation_data["X"],
                validation_data["y"],
            )

        callbacks = []

        if (
                validation_tuple is not None
                and self.patience is not None
        ):
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=self.patience,
                    restore_best_weights=True,
                )
            )

        history = self.model.fit(
            train_data["X"],
            train_data["y"],
            validation_data=validation_tuple,
            epochs=self.epochs,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            callbacks=callbacks,
            verbose=self.verbose,
        )

        return history.history

    def predict(
            self,
            split_data,
    ):
        """
        Predict one split.
        """

        predictions = self.model.predict(
            split_data["X"],
            batch_size=self.batch_size,
            verbose=0,
        )

        return predictions


class LinearL2Forecaster(BaseForecaster):
    """
    L2-regularized linear forecaster for multi-step forecasting.

    The sequence input is flattened and mapped directly to the
    complete forecast horizon using a single linear Dense layer.
    """

    def __init__(
            self,
            l2=0.01,
            learning_rate=0.001,
            loss="mse",
            epochs=100,
            batch_size=32,
            patience=20,
            verbose=0,
            shuffle=True,
            random_seed=None,
    ):
        super().__init__()

        self.l2 = l2
        self.learning_rate = learning_rate
        self.loss = loss
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.verbose = verbose
        self.shuffle = shuffle
        self.random_seed = random_seed

        self.model_name_ = "LinearL2"
        self.input_shape = None
        self.forecast_horizon = None

    def build_model(self, realization):
        """
        Build the L2-regularized linear model.
        """

        self.model = None

        train_data = realization["train"]

        X_train = train_data["X"]
        y_train = train_data["y"]

        if self.random_seed is not None:
            tf.keras.utils.set_random_seed(
                self.random_seed
            )

        self.input_shape = X_train.shape[1:]
        self.forecast_horizon = y_train.shape[1]

        self.model = tf.keras.Sequential([
            tf.keras.layers.Input(
                shape=self.input_shape
            ),

            tf.keras.layers.Flatten(),

            tf.keras.layers.Dense(
                self.forecast_horizon,
                activation="linear",
                kernel_regularizer=(
                    tf.keras.regularizers.L2(
                        self.l2
                    )
                ),
            ),
        ])

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=self.learning_rate
            ),
            loss=self.loss,
        )

    def fit(
            self,
            train_data,
            validation_data=None,
    ):
        """
        Fit the linear model.
        """

        validation_tuple = None

        if validation_data is not None:
            validation_tuple = (
                validation_data["X"],
                validation_data["y"],
            )

        callbacks = []

        if (
                validation_tuple is not None
                and self.patience is not None
        ):
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=self.patience,
                    restore_best_weights=True,
                )
            )

        history = self.model.fit(
            train_data["X"],
            train_data["y"],
            validation_data=validation_tuple,
            epochs=self.epochs,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            callbacks=callbacks,
            verbose=self.verbose,
        )

        return history.history

    def predict(
            self,
            split_data,
    ):
        """
        Predict one split.
        """

        return self.model.predict(
            split_data["X"],
            batch_size=self.batch_size,
            verbose=0,
        )
