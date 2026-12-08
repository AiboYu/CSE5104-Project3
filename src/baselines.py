"""Course baseline models: Linear Regression, k-NN, Decision Tree.

Each model is evaluated with the *same* fixed 5-fold cross-validation folds,
fitting a fresh ``SteamPreprocessor`` inside every training fold (no leakage).
RMSE is the primary selection metric; MAE is secondary. All Phase 3 numbers are
cross-validation results, not final hold-out test results.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from .evaluation import mae, mean_std, rmse
from .preprocess import SteamPreprocessor

# ---------------------------------------------------------------------------
# Documented search budgets
# ---------------------------------------------------------------------------
KNN_N_NEIGHBORS = [3, 5, 10, 15, 25, 50]
KNN_WEIGHTS = ["uniform", "distance"]

TREE_MAX_DEPTH = [3, 6, 10, 15, None]  # None = unconstrained depth
TREE_MIN_SAMPLES_SPLIT = [2, 10, 50]
TREE_MIN_SAMPLES_LEAF = [1, 5]

N_JOBS = 1  # single-threaded for reproducible, comparable timing


# ---------------------------------------------------------------------------
# Core cross-validation loop
# ---------------------------------------------------------------------------
def cross_validate(
    model,
    train_df: pd.DataFrame,
    folds: list[dict],
    preprocessor_cls=SteamPreprocessor,
    compute_train_metrics: bool = False,
) -> dict:
    """Run the fixed 5-fold CV with per-fold preprocessing fit.

    ``folds`` must be the saved CV definitions (full-dataset positional indices).
    A fresh preprocessor is fit on each fold's training rows only; validation
    rows are transformed with the fold-fitted preprocessor.
    """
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
        # Fold indices are full-dataset positional labels (0..27074). Use
        # label-based .loc so they resolve correctly against the training
        # partition (which retains those original index labels).
        X_tr = train_df.loc[tr_idx]
        X_va = train_df.loc[va_idx]
        y_tr = X_tr["target"].to_numpy()
        y_va = X_va["target"].to_numpy()

        prep = preprocessor_cls(kind="baseline")
        t0 = time.perf_counter()
        prep.fit(X_tr)
        Xtr = prep.transform(X_tr)
        Xva = prep.transform(X_va)
        t1 = time.perf_counter()

        m = clone(model)
        m.fit(Xtr, y_tr)
        t2 = time.perf_counter()

        pred_va = m.predict(Xva)
        t3 = time.perf_counter()

        out["folds_rmse"].append(rmse(y_va, pred_va))
        out["folds_mae"].append(mae(y_va, pred_va))
        out["preprocess_times"].append(t1 - t0)
        out["train_times"].append(t2 - t1)
        out["predict_times"].append(t3 - t2)

        if compute_train_metrics:
            pred_tr = m.predict(Xtr)
            out["folds_train_rmse"].append(rmse(y_tr, pred_tr))
            out["folds_train_mae"].append(mae(y_tr, pred_tr))
        else:
            out["folds_train_rmse"].append(float("nan"))
            out["folds_train_mae"].append(float("nan"))
    return out


def final_benchmark(model, train_df: pd.DataFrame) -> dict:
    """Time a final model on the *full* training partition (no test data).

    Returns preprocess / train / predict wall-clock seconds (time.perf_counter).
    Predict time is measured on the 21,660 training samples (test set held out).
    """
    prep = SteamPreprocessor(kind="baseline")
    t0 = time.perf_counter()
    prep.fit(train_df)
    X = prep.transform(train_df)
    t1 = time.perf_counter()
    y = train_df["target"].to_numpy()

    m = clone(model)
    m.fit(X, y)
    t2 = time.perf_counter()
    m.predict(X)
    t3 = time.perf_counter()
    return {
        "preprocess_time": t1 - t0,
        "train_time": t2 - t1,
        "predict_time": t3 - t2,
    }


def _summarize(name, best_params, cv, search_time, final_times) -> dict:
    mean_rmse, std_rmse = mean_std(cv["folds_rmse"])
    mean_mae, std_mae = mean_std(cv["folds_mae"])
    return {
        "name": name,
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


# ---------------------------------------------------------------------------
# Per-model runners
# ---------------------------------------------------------------------------
def run_linear(train_df: pd.DataFrame, folds: list[dict]) -> dict:
    """Linear Regression: ordinary least squares (no hyperparameters)."""
    model = LinearRegression()
    t0 = time.perf_counter()
    cv = cross_validate(model, train_df, folds)
    search_time = time.perf_counter() - t0
    final_times = final_benchmark(model, train_df)
    return _summarize("linear", {"solver": "least squares (default)"}, cv,
                      search_time, final_times)


def run_knn(train_df: pd.DataFrame, folds: list[dict]) -> tuple[dict, pd.DataFrame]:
    """k-NN: euclidean grid over n_neighbors x weights; Manhattan at the best."""
    records = []
    best_rmse = float("inf")
    best_params = None
    best_cv = None
    t0 = time.perf_counter()

    # Stage 1 — euclidean grid
    for k in KNN_N_NEIGHBORS:
        for w in KNN_WEIGHTS:
            model = KNeighborsRegressor(n_neighbors=k, weights=w, metric="euclidean",
                                        n_jobs=N_JOBS)
            cv = cross_validate(model, train_df, folds)
            mr, sr = mean_std(cv["folds_rmse"])
            records.append({"n_neighbors": k, "weights": w, "metric": "euclidean",
                            "mean_rmse": mr, "std_rmse": sr,
                            "mean_mae": float(np.mean(cv["folds_mae"]))})
            if mr < best_rmse:
                best_rmse, best_params, best_cv = mr, {
                    "n_neighbors": k, "weights": w, "metric": "euclidean"}, cv

    # Stage 2 — Manhattan at the best (n_neighbors, weights)
    k, w = best_params["n_neighbors"], best_params["weights"]
    model = KNeighborsRegressor(n_neighbors=k, weights=w, metric="manhattan",
                                n_jobs=N_JOBS)
    cv = cross_validate(model, train_df, folds)
    mr, sr = mean_std(cv["folds_rmse"])
    records.append({"n_neighbors": k, "weights": w, "metric": "manhattan",
                    "mean_rmse": mr, "std_rmse": sr,
                    "mean_mae": float(np.mean(cv["folds_mae"]))})
    if mr < best_rmse:
        best_rmse, best_params, best_cv = mr, {
            "n_neighbors": k, "weights": w, "metric": "manhattan"}, cv

    search_time = time.perf_counter() - t0
    best_model = KNeighborsRegressor(**best_params, n_jobs=N_JOBS)
    final_times = final_benchmark(best_model, train_df)
    summary = _summarize("knn", best_params, best_cv, search_time, final_times)
    return summary, pd.DataFrame(records)


def run_tree(train_df: pd.DataFrame, folds: list[dict]) -> tuple[dict, pd.DataFrame]:
    """Decision Tree: grid over max_depth x min_samples_split x min_samples_leaf."""
    records = []
    best_rmse = float("inf")
    best_params = None
    best_cv = None
    t0 = time.perf_counter()

    for depth in TREE_MAX_DEPTH:
        for mss in TREE_MIN_SAMPLES_SPLIT:
            for msl in TREE_MIN_SAMPLES_LEAF:
                model = DecisionTreeRegressor(
                    max_depth=depth, min_samples_split=mss,
                    min_samples_leaf=msl, random_state=42)
                cv = cross_validate(model, train_df, folds, compute_train_metrics=True)
                mr, sr = mean_std(cv["folds_rmse"])
                records.append({
                    "max_depth": depth, "min_samples_split": mss,
                    "min_samples_leaf": msl, "mean_rmse": mr, "std_rmse": sr,
                    "mean_train_rmse": float(np.mean(cv["folds_train_rmse"])),
                    "mean_mae": float(np.mean(cv["folds_mae"])),
                })
                if mr < best_rmse:
                    best_rmse, best_params, best_cv = mr, {
                        "max_depth": depth, "min_samples_split": mss,
                        "min_samples_leaf": msl, "random_state": 42}, cv

    search_time = time.perf_counter() - t0
    best_model = DecisionTreeRegressor(**best_params)
    final_times = final_benchmark(best_model, train_df)
    summary = _summarize("tree", best_params, best_cv, search_time, final_times)
    return summary, pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_all_baselines(train_df: pd.DataFrame, folds: list[dict]):
    """Run all three baselines; return (results, knn_records, tree_records)."""
    linear = run_linear(train_df, folds)
    knn, knn_df = run_knn(train_df, folds)
    tree, tree_df = run_tree(train_df, folds)
    results = {"linear": linear, "knn": knn, "tree": tree}
    return results, knn_df, tree_df
