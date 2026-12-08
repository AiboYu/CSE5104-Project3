"""Tests for Phase 4 CatBoost: native categoricals, folds, leakage, reproducibility."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from src.catboost_model import (
    CATBOOST_DEPTH,
    CATBOOST_ITERATIONS,
    CATBOOST_LEARNING_RATE,
    _make_model,
    cross_validate_catboost,
    run_catboost,
)
from src.preprocess import (
    PROHIBITED_FEATURES,
    SteamPreprocessor,
    clean_data,
    load_cv_folds,
    load_raw_data,
    load_split,
    make_cv_splits,
)


def _small_catboost(iterations: int = 50) -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=iterations, depth=4, random_seed=42, thread_count=1,
        allow_writing_files=False, logging_level="Silent")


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


def _folds(df: pd.DataFrame) -> list[dict]:
    idx = np.arange(len(df))
    tr, _ = train_test_split(idx, test_size=0.2, random_state=42)
    return make_cv_splits(tr, save=False)


# ---------------------------------------------------------------------------
# Fixtures (real data, module scope)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cleaned() -> pd.DataFrame:
    return clean_data(load_raw_data())


@pytest.fixture(scope="module")
def split() -> tuple[np.ndarray, np.ndarray]:
    return load_split()


@pytest.fixture(scope="module")
def real_folds() -> list[dict]:
    return load_cv_folds()


@pytest.fixture(scope="module")
def train_df(cleaned, split) -> pd.DataFrame:
    train_idx, _ = split
    return cleaned.iloc[train_idx]


# ---------------------------------------------------------------------------
# 1. Native categorical handling + clone
# ---------------------------------------------------------------------------
def test_catboost_trains_native_categorical():
    df = _synthetic()
    prep = SteamPreprocessor(kind="catboost").fit(df)
    X = prep.transform(df)
    y = df["target"].to_numpy()
    assert prep.categorical_features == ["developer", "publisher"]
    assert pd.api.types.is_string_dtype(X["developer"].dtype)
    m = _small_catboost()
    m.fit(X, y, cat_features=prep.categorical_features)
    pred = m.predict(X)
    assert np.isfinite(pred).all()


def test_catboost_clone_works():
    m = _small_catboost()
    m2 = clone(m)
    assert m2.get_params()["random_seed"] == 42
    assert m2.get_params()["thread_count"] == 1


def test_catboost_handles_unseen_categories():
    df = _synthetic()
    prep = SteamPreprocessor(kind="catboost").fit(df)
    X = prep.transform(df)
    y = df["target"].to_numpy()
    m = _small_catboost()
    m.fit(X, y, cat_features=prep.categorical_features)
    unseen = df.head(3).copy()
    unseen["developer"] = "NeverSeenDeveloper"
    unseen["publisher"] = "NeverSeenPublisher"
    Xu = prep.transform(unseen)
    pred = m.predict(Xu)
    assert np.isfinite(pred).all()


# ---------------------------------------------------------------------------
# 2. CV uses folds; finite metrics; reproducibility
# ---------------------------------------------------------------------------
def test_cross_validate_catboost_finite():
    df = _synthetic()
    folds = _folds(df)
    cv = cross_validate_catboost(_small_catboost(), df, folds)
    assert len(cv["folds_rmse"]) == 5
    assert all(np.isfinite(r) for r in cv["folds_rmse"])
    assert all(np.isfinite(r) for r in cv["folds_mae"])
    assert all(np.isfinite(r) for r in cv["folds_train_rmse"])


def test_cross_validate_catboost_reproducible():
    df = _synthetic()
    folds = _folds(df)
    a = cross_validate_catboost(_small_catboost(), df, folds)
    b = cross_validate_catboost(_small_catboost(), df, folds)
    assert a["folds_rmse"] == b["folds_rmse"]


def test_run_catboost_best_params_in_space():
    df = _synthetic(n=150)
    folds = _folds(df)
    summary, records = run_catboost(df, folds)
    p = summary["best_params"]
    assert p["depth"] in CATBOOST_DEPTH
    assert p["iterations"] in CATBOOST_ITERATIONS
    assert p["learning_rate"] in CATBOOST_LEARNING_RATE
    assert p["l2_leaf_reg"] in (1.0, 3.0, 10.0)
    assert np.isfinite(summary["mean_rmse"])
    assert len(records) == 14  # 12 grid + 2 l2 refinement


# ---------------------------------------------------------------------------
# 3. No prohibited features; folds reused from saved definitions
# ---------------------------------------------------------------------------
def test_catboost_no_prohibited_features(cleaned, split):
    train_idx, _ = split
    train = cleaned.iloc[train_idx]
    X = SteamPreprocessor(kind="catboost").fit(train).transform(train)
    assert set(X.columns).isdisjoint(set(PROHIBITED_FEATURES))


def test_catboost_reuses_saved_folds(train_df, real_folds):
    # The 5 saved folds tile the training partition; val is disjoint from test.
    assert len(real_folds) == 5
    total = 0
    for f in real_folds:
        assert len(np.intersect1d(f["train_index"], f["val_index"])) == 0
        total += len(f["val_index"])
    assert total == len(train_df) == 21660
