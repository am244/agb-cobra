"""The underlying estimators ("machines") aggregated by COBRA.

Seven conventional allometric forms (the paper's table of conventional model forms):

    power_law_DBH      AGB = a DBH^b                         non-linear least squares, arithmetic scale
    power_law_H        AGB = a H^b                           non-linear least squares, arithmetic scale
    power_law_log_DBH  log(AGB) = log a + b log DBH          ordinary least squares on the log scale
                       ("log" in this table is log(1 + x), see below)
    power_law_log_H    log(AGB) = log a + b log H
    multiple_1         log(AGB) = log a + b log DBH + c (log DBH)^2 + d (log DBH)^3 + e log rho
    multiple_2         log(AGB) = log a + b log DBH + c log H + d log rho
    multiple_3         log(AGB) = log a + b log(rho DBH^2 H)

The two arithmetic-scale power laws are fitted with ``PowerLawRegressor`` (scipy's ``curve_fit``),
which estimates a and b directly on untransformed AGB (Packard 2013). The log-scale forms use
log1p and expm1 for the transform and its inverse.

Five tree-based learners with scikit-learn / LightGBM default settings, and one multi-layer
perceptron (two hidden layers of 64 units, no early stopping; its inputs are standardised, AGB is in
kg as for the other learners). Every estimator with a random component, and every target encoder,
is given an explicit ``random_state``.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from lightgbm import LGBMRegressor
from scipy.optimize import curve_fit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .config import ALLOMETRIC_MACHINES, ML_MACHINES, MLP_HIDDEN_LAYERS, MLP_MAX_ITERATIONS, RANDOM_SEED
from .data_preprocessing import make_ml_preprocessor

ALLOMETRIC_FEATURES = {
    "power_law_DBH": ["DBH_cm"],
    "power_law_H": ["height_m"],
    "power_law_log_DBH": ["DBH_cm"],
    "power_law_log_H": ["height_m"],
    "multiple_1": ["DBH_cm", "wood_density"],
    "multiple_2": ["DBH_cm", "height_m", "wood_density"],
    "multiple_3": ["DBH_cm", "height_m", "wood_density"],
}
ARITHMETIC_POWER_LAWS = {"power_law_DBH", "power_law_H"}
LOG_FEATURES_AND_TARGET = {"power_law_log_DBH", "power_law_log_H", "multiple_2", "multiple_3"}


def _power_law(x, a, b):
    return a * np.power(x, b)


class PowerLawRegressor(BaseEstimator, RegressorMixin):
    """y = a x^b for one positive predictor, fitted by non-linear least squares on the original scale.

    The log-log ordinary least squares fit provides the starting values; ``curve_fit`` then
    minimises the squared error in the units of y. Deterministic (no random component).

    Fitted attributes: ``a_``, ``b_``.
    """

    def __init__(self, max_iterations: int = 10000):
        self.max_iterations = max_iterations

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        x = np.asarray(X, dtype=float).reshape(len(y), -1)
        if x.shape[1] != 1:
            raise ValueError("PowerLawRegressor takes exactly one predictor")
        x = x[:, 0]
        if np.any(x <= 0):
            raise ValueError("the predictor must be positive")
        positive = y > 0
        b0, log_a0 = np.polyfit(np.log(x[positive]), np.log(y[positive]), 1)
        (self.a_, self.b_), _ = curve_fit(_power_law, x, y, p0=(np.exp(log_a0), b0), maxfev=self.max_iterations)
        return self

    def predict(self, X):
        x = np.asarray(X, dtype=float).reshape(-1)
        return _power_law(x, self.a_, self.b_)


def _multiple_1_features(X: np.ndarray) -> np.ndarray:
    """[log DBH, (log DBH)^2, (log DBH)^3, log rho] from columns [DBH_cm, wood_density]."""
    out = np.zeros((X.shape[0], 4))
    out[:, 0] = np.log1p(X[:, 0])
    out[:, 1] = out[:, 0] ** 2
    out[:, 2] = out[:, 0] ** 3
    out[:, 3] = np.log1p(X[:, 1])
    return out


def _multiple_3_features(X: np.ndarray) -> np.ndarray:
    """rho * DBH^2 * H from columns [DBH_cm, height_m, wood_density] (log applied afterwards)."""
    return (X[:, 2] * X[:, 0] ** 2 * X[:, 1]).reshape(-1, 1)


def make_allometric_machine(name: str) -> Pipeline:
    if name not in ALLOMETRIC_FEATURES:
        raise KeyError(name)
    steps = [("select", ColumnTransformer([("keep", "passthrough", ALLOMETRIC_FEATURES[name])], remainder="drop"))]
    if name in ARITHMETIC_POWER_LAWS:
        steps.append(("model", PowerLawRegressor()))
        return Pipeline(steps)
    model = LinearRegression()
    if name == "multiple_1":
        steps.append(("features", FunctionTransformer(_multiple_1_features, validate=True)))
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    if name == "multiple_3":
        steps.append(("features", FunctionTransformer(_multiple_3_features, validate=True)))
    if name in LOG_FEATURES_AND_TARGET:
        steps.append(("log", FunctionTransformer(np.log1p, validate=True)))
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    steps.append(("model", model))
    return Pipeline(steps)


def make_ml_machine(name: str, random_state: int = RANDOM_SEED, n_jobs: Optional[int] = None) -> Pipeline:
    """One machine learning machine: its own encoder (never shared with another machine) and a seeded model.

    The multi-layer perceptron ("mlp") also has its inputs standardised (mean 0, standard deviation 1,
    learned on D_k); the tree-based machines take the encoded inputs as they are.
    """
    models = {
        "decision_tree": lambda: DecisionTreeRegressor(random_state=random_state),
        "random_forest": lambda: RandomForestRegressor(random_state=random_state, n_jobs=n_jobs),
        "bagging_regressor": lambda: BaggingRegressor(random_state=random_state, n_jobs=n_jobs),
        "boosting_regressor": lambda: GradientBoostingRegressor(random_state=random_state),
        "lightgbm": lambda: LGBMRegressor(random_state=random_state, verbose=-1, **({} if n_jobs is None else {"n_jobs": n_jobs})),
    }
    if name == "mlp":
        model = MLPRegressor(hidden_layer_sizes=MLP_HIDDEN_LAYERS, max_iter=MLP_MAX_ITERATIONS, random_state=random_state)
        return Pipeline([("preprocessor", make_ml_preprocessor(random_state).set_params(sparse_threshold=0.0)),
                         ("standardise", StandardScaler()), ("model", model)])
    if name not in models:
        raise KeyError(name)
    return Pipeline([("preprocessor", make_ml_preprocessor(random_state)), ("model", models[name]())])


def make_machines(collective: str = "combined", random_state: int = RANDOM_SEED, n_jobs: Optional[int] = None) -> Dict[str, Pipeline]:
    """Unfitted machines, in the order used in the paper's tables.

    collective : "conventional" (7 allometric forms), "ml" (5 tree-based and the multi-layer perceptron), "combined" (all 13)
    random_state : seed given to every machine learning model and every target encoder
    """
    machines: Dict[str, Pipeline] = {}
    if collective in ("ml", "combined"):
        machines.update({n: make_ml_machine(n, random_state, n_jobs) for n in ML_MACHINES})
    if collective in ("conventional", "combined"):
        machines.update({n: make_allometric_machine(n) for n in ALLOMETRIC_MACHINES})
    if not machines:
        raise ValueError(f"unknown collective {collective!r}")
    return machines
