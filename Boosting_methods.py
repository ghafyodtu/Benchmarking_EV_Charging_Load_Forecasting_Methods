from catboost import CatBoostRegressor
from forecasters import BaseForecaster
import numpy as np
import tensorflow as tf
from xgboost import XGBRegressor


class CatBoostForecaster(BaseForecaster):
    """
    CatBoost forecaster for multi-step forecasting.

    The sequence input is flattened from:

        (n_samples, sequence_length, n_features)

    to:

        (n_samples, sequence_length * n_features)

    CatBoost's MultiRMSE objective is used to predict the complete
    forecast horizon with one model.
    """

    def __init__(
            self,
            iterations=500,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=3.0,
            random_strength=1.0,
            bagging_temperature=1.0,
            loss="MultiRMSE",
            bootstrap_type="Bayesian",
            patience=50,
            verbose=0,
            task_type="CPU",
            random_seed=None,
            allow_const_label=True,
            boosting_type="Plain"

    ):
        super().__init__()

        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.random_strength = random_strength
        self.bagging_temperature = bagging_temperature
        self.loss = loss
        self.patience = patience
        self.verbose = verbose
        self.task_type = task_type
        self.random_seed = random_seed
        self.bootstrap_type = bootstrap_type
        self.model_name_ = "CatBoost"
        self.input_shape = None
        self.forecast_horizon = None
        self.allow_const_label = allow_const_label
        self.boosting_type = boosting_type

    def _flatten_X(self, X):
        """
        Flatten sequence inputs for CatBoost.

        Parameters
        ----------
        X : ndarray
            Input array with shape
            ``(n_samples, sequence_length, n_features)``.

        Returns
        -------
        ndarray
            Flattened array with shape
            ``(n_samples, sequence_length * n_features)``.
        """

        return X.reshape(X.shape[0], -1)

    def build_model(self, realization):
        """
        Build the CatBoost multi-output regression model.
        """
        self.model = None
        train_data = realization["train"]

        X_train = train_data["X"]
        y_train = train_data["y"]

        self.input_shape = X_train.shape[1:]
        self.forecast_horizon = y_train.shape[1]

        seed = (
            0
            if self.random_seed is None
            else self.random_seed
        )

        self.model = CatBoostRegressor(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            l2_leaf_reg=self.l2_leaf_reg,
            random_strength=self.random_strength,
            bagging_temperature=self.bagging_temperature,
            loss_function=self.loss,
            eval_metric=self.loss,
            random_seed=seed,
            task_type=self.task_type,
            verbose=self.verbose,
            bootstrap_type=self.bootstrap_type,
            allow_writing_files=False,
            allow_const_label=self.allow_const_label,
            boosting_type=self.boosting_type

        )

    def fit(
            self,
            train_data,
            validation_data=None,
    ):
        """
        Train the CatBoost model.

        Parameters
        ----------
        train_data : dict
            Training split containing ``X`` and ``y``.

        validation_data : dict, optional
            Validation split used for model selection and early stopping.

        Returns
        -------
        dict
            Training and validation loss history.
        """

        X_train = self._flatten_X(
            train_data["X"]
        )

        y_train = train_data["y"]

        fit_kwargs = {}

        if validation_data is not None:
            X_validation = self._flatten_X(
                validation_data["X"]
            )

            y_validation = validation_data["y"]

            fit_kwargs["eval_set"] = (
                X_validation,
                y_validation,
            )

            fit_kwargs["use_best_model"] = True

            if self.patience is not None:
                fit_kwargs["early_stopping_rounds"] = (
                    self.patience
                )

        self.model.fit(
            X_train,
            y_train,
            **fit_kwargs,
        )

        evaluation_results = (
            self.model.get_evals_result()
        )

        training_history = {}

        learn_metrics = evaluation_results.get(
            "learn",
            {},
        )

        if learn_metrics:
            metric_name = next(
                iter(learn_metrics)
            )

            training_history["loss"] = [
                float(value)
                for value in learn_metrics[metric_name]
            ]

        validation_metrics = evaluation_results.get(
            "validation",
            {},
        )

        if validation_metrics:
            metric_name = next(
                iter(validation_metrics)
            )

            training_history["val_loss"] = [
                float(value)
                for value in validation_metrics[metric_name]
            ]

        return training_history

    def predict(
            self,
            split_data,
    ):
        """
        Predict one split.

        Parameters
        ----------
        split_data : dict
            Split containing the sequence array ``X``.

        Returns
        -------
        ndarray
            Forecasts with shape
            ``(n_samples, forecast_horizon)``.
        """

        X = self._flatten_X(
            split_data["X"]
        )

        predictions = self.model.predict(X)

        return np.asarray(predictions)


class XGBoostForecaster(BaseForecaster):
    """
    XGBoost forecaster for multi-step forecasting.

    The sequence input is flattened from:

        (n_samples, sequence_length, n_features)

    to:

        (n_samples, sequence_length * n_features)

    One XGBoost estimator predicts the complete forecast horizon using
    XGBoost's multi-output regression support.
    """

    def __init__(
            self,
            n_estimators=1000,
            max_depth=6,
            learning_rate=0.05,
            min_child_weight=1.0,
            gamma=0.0,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=1.0,
            objective="reg:squarederror",
            eval_metric="rmse",
            multi_output_strategy="one_output_per_tree",
            tree_method="hist",
            device="cpu",
            patience=50,
            verbose=False,
            n_jobs=-1,
            random_seed=None,
    ):
        super().__init__()

        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight
        self.gamma = gamma
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.objective = objective
        self.eval_metric = eval_metric
        self.multi_output_strategy = multi_output_strategy
        self.tree_method = tree_method
        self.device = device
        self.patience = patience
        self.verbose = verbose
        self.n_jobs = n_jobs
        self.random_seed = random_seed

        self.model_name_ = "XGBoost"
        self.input_shape = None
        self.forecast_horizon = None

    def _flatten_X(self, X):
        """
        Flatten sequence inputs for XGBoost.

        Parameters
        ----------
        X : ndarray
            Input data with shape
            ``(n_samples, sequence_length, n_features)``.

        Returns
        -------
        ndarray
            Flattened input with shape
            ``(n_samples, sequence_length * n_features)``.
        """

        return X.reshape(X.shape[0], -1)

    def build_model(self, realization):
        """
        Build the XGBoost multi-output regression model.
        """
        self.model = None
        train_data = realization["train"]

        X_train = train_data["X"]
        y_train = train_data["y"]

        self.input_shape = X_train.shape[1:]
        self.forecast_horizon = y_train.shape[1]

        seed = (
            0
            if self.random_seed is None
            else self.random_seed
        )

        self.model = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_weight=self.min_child_weight,
            gamma=self.gamma,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            objective=self.objective,
            eval_metric=self.eval_metric,
            multi_strategy=self.multi_output_strategy,
            tree_method=self.tree_method,
            device=self.device,
            early_stopping_rounds=self.patience,
            random_state=seed,
            n_jobs=self.n_jobs,
        )

    def fit(
            self,
            train_data,
            validation_data=None,
    ):
        """
        Train the XGBoost model.

        Parameters
        ----------
        train_data : dict
            Training split containing ``X`` and ``y``.

        validation_data : dict, optional
            Validation split used for monitoring and early stopping.

        Returns
        -------
        dict
            Training and validation metric history.
        """

        X_train = self._flatten_X(
            train_data["X"]
        )

        y_train = train_data["y"]

        fit_kwargs = {
            "verbose": self.verbose,
            "eval_set": [(X_train, y_train)],
        }

        self.model.set_params(
            early_stopping_rounds=(
                self.patience if validation_data is not None else None
            )
        )

        if validation_data is not None:
            X_validation = self._flatten_X(
                validation_data["X"]
            )

            y_validation = validation_data["y"]

            fit_kwargs["eval_set"].append(
                (X_validation, y_validation)
            )

        self.model.fit(
            X_train,
            y_train,
            **fit_kwargs,
        )

        evaluation_results = (
            self.model.evals_result()
        )

        training_history = {}

        validation_0 = evaluation_results.get(
            "validation_0",
            {},
        )

        if validation_0:
            metric_name = next(
                iter(validation_0)
            )

            training_history["loss"] = [
                float(value)
                for value in validation_0[metric_name]
            ]

        validation_1 = evaluation_results.get(
            "validation_1",
            {},
        )

        if validation_1:
            metric_name = next(
                iter(validation_1)
            )

            training_history["val_loss"] = [
                float(value)
                for value in validation_1[metric_name]
            ]

        return training_history

    def predict(
            self,
            split_data,
    ):
        """
        Predict one split.

        Parameters
        ----------
        split_data : dict
            Split containing the sequence input ``X``.

        Returns
        -------
        ndarray
            Forecast array with shape
            ``(n_samples, forecast_horizon)``.
        """

        X = self._flatten_X(
            split_data["X"]
        )

        predictions = self.model.predict(X)

        return np.asarray(predictions)
