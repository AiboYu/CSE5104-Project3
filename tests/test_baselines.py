"""Tests for Phase 3 baseline models and their CV/tuning machinery.

Covers: models train & predict finite; CV uses exactly the approved folds;
preprocessing is fit only on fold-training rows; reproducibility; frequency
scaling; prohibited features; hold-out test set never used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from src.baselines import cross_validate, run_knn, run_linear, run_tree
from src.evaluation import mae, rmse
from src.preprocess import (
    PROHIBITED_FEATURES,
    SteamPreprocessor,
    clean_data,
    load_cv_folds,
    load_raw_data,
    load_split,
    make_cv_splits,
)


# ---------------------------------------------------------------------------
# Fixtures (real data, module scope — used for fold-integrity checks only)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cleaned() -> pd.DataFrame:
    return clean_data(load_raw_data())


@pytest.fixture(scope="module")
def split() -> tuple[np.ndarray, np.ndarray]:
    return load_split()


@pytest.fixture(scope="module")
def folds() -> list[dict]:
    return load_cv_folds()


@pytest.fixture(scope="module")
def train_df(cleaned, split) -> pd.DataFrame:
    train_idx, _ = split
    return cleaned.iloc[train_idx]


def _synthetic(n: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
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
        }
    )
    return clean_data(df)


def _synthetic_folds(df: pd.DataFrame) -> list[dict]:
    idx = np.arange(len(df))
    tr, _ = train_test_split(idx, test_size=0.2, random_state=42)
    return make_cv_splits(tr, save=False)


# ---------------------------------------------------------------------------
# 1. Fold integrity (real saved folds)
# ---------------------------------------------------------------------------
def test_loaded_folds_consistent(split, folds):
    train_idx, test_idx = split
    assert len(folds) == 5
    seen = set()
    for f in folds:
        assert set(f["val_index"]).issubset(set(train_idx.tolist()))
        assert set(f["val_index"]).isdisjoint(set(test_idx.tolist()))
        assert len(np.intersect1d(f["train_index"], f["val_index"])) == 0
        seen.update(f["val_index"].tolist())
    assert seen == set(train_idx.tolist())


def test_train_df_excludes_test(cleaned, split):
    train_idx, test_idx = split
    train = cleaned.iloc[train_idx]
    assert set(train.index).isdisjoint(set(test_idx.tolist()))
    assert len(train) == 21660


# ---------------------------------------------------------------------------
# 2. Models train & predict finite (synthetic, fast)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "model",
    [
        LinearRegression(),
        KNeighborsRegressor(n_neighbors=5),
        DecisionTreeRegressor(random_state=42),
    ],
)
def test_model_trains_and_predicts_finite(model, cleaned, split):
    train_idx, _ = split
    train = cleaned.iloc[train_idx].head(500)  # small slice, same schema
    prep = SteamPreprocessor(kind="baseline").fit(train)
    X = prep.transform(train)
    y = train["target"].to_numpy()
    model.fit(X, y)
    pred = model.predict(X)
    assert np.isfinite(pred).all()
    assert np.isfinite(rmse(y, pred)) and np.isfinite(mae(y, pred))


# ---------------------------------------------------------------------------
# 3. CV uses approved folds + no preprocessing leakage
# ---------------------------------------------------------------------------
def test_cross_validate_returns_five_folds(train_df, folds):
    cv = cross_validate(LinearRegression(), train_df, folds)
    assert len(cv["folds_rmse"]) == 5
    assert len(cv["folds_mae"]) == 5
    assert all(np.isfinite(r) for r in cv["folds_rmse"])
    assert all(np.isfinite(r) for r in cv["folds_mae"])


def test_preprocess_fit_never_sees_validation(train_df, folds):
    seen = []

    class SpyPrep(SteamPreprocessor):
        def fit(self, X, y=None):
            seen.append(set(X.index))
            return super().fit(X, y)

    cross_validate(LinearRegression(), train_df, folds, preprocessor_cls=SpyPrep)
    assert len(seen) == 5
    for s, f in zip(seen, folds):
        assert s == set(f["train_index"])
        assert s.isdisjoint(set(f["val_index"]))


def test_cross_validate_reproducible(train_df, folds):
    a = cross_validate(LinearRegression(), train_df, folds)
    b = cross_validate(LinearRegression(), train_df, folds)
    assert a["folds_rmse"] == b["folds_rmse"]
    assert a["folds_mae"] == b["folds_mae"]


# ---------------------------------------------------------------------------
# 4. Feature scaling / prohibited columns
# ---------------------------------------------------------------------------
def test_frequency_features_are_scaled(cleaned, split):
    train_idx, _ = split
    train = cleaned.iloc[train_idx]
    X = SteamPreprocessor(kind="baseline").fit(train).transform(train)
    for c in ("developer", "publisher"):
        assert np.allclose(X[c].mean(), 0.0, atol=1e-9)
        assert np.allclose(X[c].std(ddof=0), 1.0, atol=1e-9)


def test_no_prohibited_features_in_pipeline(cleaned, split):
    train_idx, _ = split
    train = cleaned.iloc[train_idx]
    X = SteamPreprocessor(kind="baseline").fit(train).transform(train)
    assert set(X.columns).isdisjoint(set(PROHIBITED_FEATURES))


# ---------------------------------------------------------------------------
# 5. Hyperparameter selection stays in the documented space (synthetic, fast)
# ---------------------------------------------------------------------------
def test_knn_best_params_in_space():
    df = _synthetic()
    folds = _synthetic_folds(df)
    summary, _ = run_knn(df, folds)
    p = summary["best_params"]
    assert p["n_neighbors"] in [3, 5, 10, 15, 25, 50]
    assert p["weights"] in ["uniform", "distance"]
    assert p["metric"] in ["euclidean", "manhattan"]
    assert np.isfinite(summary["mean_rmse"])


def test_tree_best_params_in_space():
    df = _synthetic()
    folds = _synthetic_folds(df)
    summary, _ = run_tree(df, folds)
    p = summary["best_params"]
    assert p["min_samples_split"] in [2, 10, 50]
    assert p["min_samples_leaf"] in [1, 5]
    assert p["random_state"] == 42
    assert np.isfinite(summary["mean_rmse"])
