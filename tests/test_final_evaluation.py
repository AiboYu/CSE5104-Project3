"""Tests for Phase 5: frozen configs, final evaluation, and error analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from src.error_analysis import (
    catboost_feature_importance,
    select_bad_cases,
    select_good_cases,
    subgroup_errors,
)
from src.evaluation import mae, rmse
from src.final_evaluation import build_predictions_df
from src.model_configs import FROZEN_PARAMS, MODEL_KIND, build_final_model
from src.preprocess import SteamPreprocessor, clean_data


def _synthetic(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "appid": rng.integers(1, 100000, n),
        "name": "Game",
        "release_date": pd.date_range("2010-01-01", periods=n, freq="3D").astype(str),
        "english": rng.integers(0, 2, n),
        "developer": rng.choice(["DevA", "DevB", "DevC", "DevD", "DevE"], n),
        "publisher": rng.choice(["PubA", "PubB", "PubC"], n),
        "platforms": rng.choice(["windows", "windows;mac", "windows;mac;linux", "linux"], n),
        "required_age": rng.integers(0, 18, n),
        "categories": rng.choice(["Single-player", "Multi-player", "Single-player;Multi-player", "Co-op"], n),
        "genres": rng.choice(["Action", "Indie", "RPG", "Action;Indie", "Strategy"], n),
        "steamspy_tags": "Indie;Action",
        "achievements": rng.integers(0, 500, n),
        "positive_ratings": rng.integers(0, 10000, n),
        "negative_ratings": rng.integers(0, 1000, n),
        "average_playtime": rng.integers(0, 1000, n),
        "median_playtime": rng.integers(0, 500, n),
        "owners": "0-20000",
        "price": rng.uniform(0, 60, n),
    })
    return clean_data(df)


# ---------------------------------------------------------------------------
# 1. Frozen configs match the approved specification exactly
# ---------------------------------------------------------------------------
def test_frozen_params_match_spec():
    assert FROZEN_PARAMS["linear"] == {"solver": "least squares (OLS)"}
    assert FROZEN_PARAMS["knn"] == {"n_neighbors": 15, "weights": "distance",
                                    "metric": "manhattan", "n_jobs": 1}
    assert FROZEN_PARAMS["tree"] == {"max_depth": 10, "min_samples_split": 50,
                                     "min_samples_leaf": 5, "random_state": 42}
    assert FROZEN_PARAMS["catboost"] == {
        "depth": 8, "iterations": 600, "learning_rate": 0.1, "l2_leaf_reg": 3.0,
        "boosting_type": "Plain", "random_seed": 42, "thread_count": 1,
        "loss_function": "RMSE"}


def test_build_final_model_types():
    assert isinstance(build_final_model("linear"), LinearRegression)
    assert isinstance(build_final_model("knn"), KNeighborsRegressor)
    assert isinstance(build_final_model("tree"), DecisionTreeRegressor)
    assert isinstance(build_final_model("catboost"), CatBoostRegressor)


def test_model_kind_mapping():
    assert MODEL_KIND == {"linear": "baseline", "knn": "baseline",
                          "tree": "baseline", "catboost": "catboost"}


# ---------------------------------------------------------------------------
# 2. Metrics / predictions construction
# ---------------------------------------------------------------------------
def test_metrics_match_numpy():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([1.1, 1.9, 3.2])
    assert np.isclose(rmse(y, p), float(np.sqrt(np.mean((y - p) ** 2))))
    assert np.isclose(mae(y, p), float(np.mean(np.abs(y - p))))


def test_predictions_df_shape_and_residuals():
    test_df = _synthetic(n=50)
    y = test_df["target"].to_numpy()
    rng = np.random.default_rng(0)
    results = {m: {"pred": y + rng.normal(0, 0.1, len(y))}
               for m in ("linear", "knn", "tree", "catboost")}
    out = build_predictions_df(test_df, results)
    assert len(out) == 50
    for m in ("linear", "knn", "tree", "catboost"):
        assert f"{m}_pred" in out.columns
        assert f"{m}_residual" in out.columns
    assert np.allclose(out["catboost_residual"],
                       out["catboost_pred"] - out["target"])


# ---------------------------------------------------------------------------
# 3. Error analysis helpers
# ---------------------------------------------------------------------------
def test_subgroup_errors_no_nan():
    df = _synthetic(n=200)
    idx = np.arange(len(df))
    train_df, test_df = df.iloc[idx[:160]], df.iloc[idx[160:]]
    y = test_df["target"].to_numpy()
    results = {"catboost": {"pred": np.zeros_like(y)}}
    out = subgroup_errors(train_df, test_df, results)
    assert not out.isna().any().any()
    assert "n_test" in out.columns and "catboost_mae" in out.columns


def test_good_bad_cases_from_real_rows():
    df = _synthetic(n=200)
    idx = np.arange(len(df))
    test_df = df.iloc[idx[160:]]
    y = test_df["target"].to_numpy()
    rng = np.random.default_rng(0)
    results = {
        "linear": {"pred": y + rng.normal(0, 0.5, len(y))},
        "knn": {"pred": y + rng.normal(0, 0.8, len(y))},
        "tree": {"pred": y + rng.normal(0, 0.5, len(y))},
        "catboost": {"pred": y.copy()},
    }
    good = select_good_cases(test_df, results, n=3)
    bad = select_bad_cases(test_df, results, n=3)
    assert len(good) == 3 and len(bad) == 3
    assert set(good["appid"]).issubset(set(test_df["appid"]))
    assert set(bad["appid"]).issubset(set(test_df["appid"]))
    assert "baseline_beats_catboost" in bad.columns


def test_feature_importance_sorted():
    df = _synthetic(n=150)
    prep = SteamPreprocessor(kind="catboost").fit(df)
    X = prep.transform(df)
    m = CatBoostRegressor(iterations=30, depth=4, random_seed=42, thread_count=1,
                          allow_writing_files=False, logging_level="Silent")
    m.fit(X, df["target"].to_numpy(), cat_features=prep.categorical_features)
    imp = catboost_feature_importance({"catboost": {"model": m, "prep": prep}})
    assert len(imp) == len(prep.get_feature_names_out())
    assert imp["importance"].is_monotonic_decreasing
