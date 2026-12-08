"""CatBoost regression with native categorical handling, tuned with the fixed 5-fold CV.

Reuses ``SteamPreprocessor(kind="catboost")`` (developer/publisher preserved as
native categorical strings; no numerical scaling). Fits a fresh preprocessor
inside every CV training fold. Fixed iteration counts (no early stopping) for
reproducible cross-validation.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import clone

from .evaluation import mae, mean_std, rmse
from .preprocess import SteamPreprocessor

# ---------------------------------------------------------------------------
# Documented search budget
# ---------------------------------------------------------------------------
CATBOOST_DEPTH = [4, 6, 8]
CATBOOST_ITERATIONS = [300, 600]
CATBOOST_LEARNING_RATE = [0.03, 0.1]
CATBOOST_L2_LEAF_REG_DEFAULT = 3.0
CATBOOST_L2_LEAF_REG_EXTRA = [1.0, 10.0]  # small extra search at the best config


def _make_model(depth, iterations, learning_rate, l2_leaf_reg) -> CatBoostRegressor:
    """A CatBoostRegressor with deterministic, comparable settings.

    ``boosting_type="Plain"`` is standard gradient boosting (Ordered Boosting is
    NOT enabled). Native categorical handling (target statistics) is used for
    developer/publisher via ``cat_features`` at fit time.
    """
    return CatBoostRegressor(
        loss_function="RMSE",
        depth=depth,
        iterations=iterations,
        learning_rate=learning_rate,
        l2_leaf_reg=l2_leaf_reg,
        boosting_type="Plain",
        random_seed=42,
        thread_count=1,
        allow_writing_files=False,
        logging_level="Silent",
    )


def cross_validate_catboost(model, train_df: pd.DataFrame, folds: list[dict]) -> dict:
    """5-fold CV with per-fold CatBoost preprocessing fit (no leakage)."""
    out = {
        "folds_rmse": [],
        "folds_mae": [],
        "folds_train_rmse": [],
        "folds_train_mae": [],
        "preprocess_times": [],
        "train_times": [],
        "predict_times": [],
    }
    for fold in folds:
        tr_idx = fold["train_index"]
        va_idx = fold["val_index"]
        X_tr = train_df.loc[tr_idx]
        X_va = train_df.loc[va_idx]
        y_tr = X_tr["target"].to_numpy()
        y_va = X_va["target"].to_numpy()

        prep = SteamPreprocessor(kind="catboost")
        t0 = time.perf_counter()
        prep.fit(X_tr)
        Xtr = prep.transform(X_tr)
        Xva = prep.transform(X_va)
        t1 = time.perf_counter()

        m = clone(model)
        m.fit(Xtr, y_tr, cat_features=prep.categorical_features)
        t2 = time.perf_counter()

        pred_va = m.predict(Xva)
        t3 = time.perf_counter()
        pred_tr = m.predict(Xtr)

        out["folds_rmse"].append(rmse(y_va, pred_va))
        out["folds_mae"].append(mae(y_va, pred_va))
        out["folds_train_rmse"].append(rmse(y_tr, pred_tr))
        out["folds_train_mae"].append(mae(y_tr, pred_tr))
        out["preprocess_times"].append(t1 - t0)
        out["train_times"].append(t2 - t1)
        out["predict_times"].append(t3 - t2)
    return out


def final_benchmark(model, train_df: pd.DataFrame) -> dict:
    """Time the final CatBoost model on the full training partition."""
    prep = SteamPreprocessor(kind="catboost")
    t0 = time.perf_counter()
    prep.fit(train_df)
    X = prep.transform(train_df)
    t1 = time.perf_counter()
    y = train_df["target"].to_numpy()

    m = clone(model)
    m.fit(X, y, cat_features=prep.categorical_features)
    t2 = time.perf_counter()
    m.predict(X)
    t3 = time.perf_counter()
    return {
        "preprocess_time": t1 - t0,
        "train_time": t2 - t1,
        "predict_time": t3 - t2,
    }


def learning_curve(model, train_df: pd.DataFrame, fold: dict):
    """Train vs validation RMSE across boosting iterations (fold 0).

    Uses ``eval_set`` only for monitoring — it does not alter the trained model
    and the validation data is a CV fold inside the training partition.
    """
    tr_idx = fold["train_index"]
    va_idx = fold["val_index"]
    X_tr = train_df.loc[tr_idx]
    X_va = train_df.loc[va_idx]
    y_tr = X_tr["target"].to_numpy()
    y_va = X_va["target"].to_numpy()

    prep = SteamPreprocessor(kind="catboost").fit(X_tr)
    Xtr = prep.transform(X_tr)
    Xva = prep.transform(X_va)

    m = clone(model)
    m.fit(Xtr, y_tr, cat_features=prep.categorical_features, eval_set=(Xva, y_va))
    evals = m.get_evals_result()
    train = evals["learn"]["RMSE"]
    valid = evals["validation"]["RMSE"]
    return train, valid


def _summarize(best_params, cv, search_time, final_times) -> dict:
    mean_rmse, std_rmse = mean_std(cv["folds_rmse"])
    mean_mae, std_mae = mean_std(cv["folds_mae"])
    return {
        "name": "catboost",
        "best_params": best_params,
        "folds_rmse": [float(x) for x in cv["folds_rmse"]],
        "folds_mae": [float(x) for x in cv["folds_mae"]],
        "folds_train_rmse": [float(x) for x in cv["folds_train_rmse"]],
        "mean_rmse": float(mean_rmse),
        "std_rmse": float(std_rmse),
        "mean_mae": float(mean_mae),
        "std_mae": float(std_mae),
        "search_time": float(search_time),
        "final_preprocess_time": float(final_times["preprocess_time"]),
        "final_train_time": float(final_times["train_time"]),
        "final_predict_time": float(final_times["predict_time"]),
    }


def run_catboost(train_df: pd.DataFrame, folds: list[dict]) -> tuple[dict, pd.DataFrame]:
    """Grid search over depth x iterations x learning_rate (+ small l2 search)."""
    records = []
    best_rmse = float("inf")
    best_params = None
    best_cv = None
    t0 = time.perf_counter()

    for depth in CATBOOST_DEPTH:
        for iterations in CATBOOST_ITERATIONS:
            for lr in CATBOOST_LEARNING_RATE:
                model = _make_model(depth, iterations, lr, CATBOOST_L2_LEAF_REG_DEFAULT)
                cv = cross_validate_catboost(model, train_df, folds)
                mr, sr = mean_std(cv["folds_rmse"])
                records.append({
                    "depth": depth, "iterations": iterations, "learning_rate": lr,
                    "l2_leaf_reg": CATBOOST_L2_LEAF_REG_DEFAULT,
                    "mean_rmse": mr, "std_rmse": sr,
                    "mean_mae": float(np.mean(cv["folds_mae"])),
                    "mean_train_rmse": float(np.mean(cv["folds_train_rmse"])),
                })
                if mr < best_rmse:
                    best_rmse, best_params, best_cv = mr, {
                        "depth": depth, "iterations": iterations,
                        "learning_rate": lr, "l2_leaf_reg": CATBOOST_L2_LEAF_REG_DEFAULT}, cv

    # Small l2_leaf_reg refinement at the best (depth, iterations, lr)
    d, it, lr = best_params["depth"], best_params["iterations"], best_params["learning_rate"]
    for l2 in CATBOOST_L2_LEAF_REG_EXTRA:
        model = _make_model(d, it, lr, l2)
        cv = cross_validate_catboost(model, train_df, folds)
        mr, sr = mean_std(cv["folds_rmse"])
        records.append({
            "depth": d, "iterations": it, "learning_rate": lr, "l2_leaf_reg": l2,
            "mean_rmse": mr, "std_rmse": sr,
            "mean_mae": float(np.mean(cv["folds_mae"])),
            "mean_train_rmse": float(np.mean(cv["folds_train_rmse"])),
        })
        if mr < best_rmse:
            best_rmse, best_params, best_cv = mr, {
                "depth": d, "iterations": it, "learning_rate": lr, "l2_leaf_reg": l2}, cv

    search_time = time.perf_counter() - t0
    best_model = _make_model(**best_params)
    final_times = final_benchmark(best_model, train_df)
    summary = _summarize(best_params, best_cv, search_time, final_times)
    return summary, pd.DataFrame(records)
