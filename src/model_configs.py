"""Frozen final model configurations.

These were fixed *before* the hold-out test set was accessed and are the
authoritative hyperparameters for final evaluation. No further tuning, feature
selection, or model selection is done using hold-out results.
"""

from __future__ import annotations

from catboost import CatBoostRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

MODEL_ORDER = ["linear", "knn", "tree", "catboost"]

# Which preprocessing pipeline each model uses.
MODEL_KIND = {
    "linear": "baseline",
    "knn": "baseline",
    "tree": "baseline",
    "catboost": "catboost",
}

# Human-readable frozen hyperparameters (serializable).
FROZEN_PARAMS = {
    "linear": {"solver": "least squares (OLS)"},
    "knn": {"n_neighbors": 15, "weights": "distance", "metric": "manhattan", "n_jobs": 1},
    "tree": {"max_depth": 10, "min_samples_split": 50, "min_samples_leaf": 5, "random_state": 42},
    "catboost": {
        "depth": 8, "iterations": 600, "learning_rate": 0.1, "l2_leaf_reg": 3.0,
        "boosting_type": "Plain", "random_seed": 42, "thread_count": 1,
        "loss_function": "RMSE",
    },
}


def build_final_model(name: str):
    """Return a fresh, untrained model with the frozen hyperparameters."""
    if name == "linear":
        return LinearRegression()
    if name == "knn":
        return KNeighborsRegressor(
            n_neighbors=15, weights="distance", metric="manhattan", n_jobs=1)
    if name == "tree":
        return DecisionTreeRegressor(
            max_depth=10, min_samples_split=50, min_samples_leaf=5, random_state=42)
    if name == "catboost":
        return CatBoostRegressor(
            depth=8, iterations=600, learning_rate=0.1, l2_leaf_reg=3.0,
            boosting_type="Plain", random_seed=42, thread_count=1,
            loss_function="RMSE", allow_writing_files=False, logging_level="Silent")
    raise ValueError(f"unknown model: {name}")
