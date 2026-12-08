"""Evaluation metrics, timing helpers, and result plotting for Phase 3+.

Metrics are computed on the log1p-transformed target, matching the proposal.
All Phase 3 metrics are *cross-validation* results, not final hold-out results.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .preprocess import FIGURES_DIR, PROJECT_ROOT

TABLES_DIR = PROJECT_ROOT / "results" / "tables"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

MODEL_COLORS = {
    "linear": "#4C72B0",
    "knn": "#DD8452",
    "tree": "#55A868",
    "catboost": "#C44E52",
}
MODEL_LABELS = {
    "linear": "Linear Regression",
    "knn": "k-NN Regression",
    "tree": "Decision Tree",
    "catboost": "CatBoost",
}


def pin_threads() -> None:
    """Pin BLAS/OpenMP/thread runtime to 1 thread for comparable timings.

    CatBoost's ``thread_count=1`` and sklearn's ``n_jobs=1`` control their own
    parallelism, but the underlying BLAS (Apple Accelerate) and OpenMP runtimes
    can still spawn threads. Pin them so wall-clock timings are comparable
    across models. Must be called before heavy numeric work begins.
    """
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def mean_std(values) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1))


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_json(obj: dict, name: str) -> Path:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / name
    path.write_text(json.dumps(obj, indent=2))
    return path


def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def fig_cv_comparison(results: dict, metric: str, filename: str | None = None) -> Path:
    """Bar chart of mean CV metric (+/- 1 std) across the given models."""
    metric = metric.lower()
    names = list(results.keys())
    means = [results[n][f"mean_{metric}"] for n in names]
    stds = [results[n][f"std_{metric}"] for n in names]
    labels = [MODEL_LABELS.get(n, n) for n in names]
    colors = [MODEL_COLORS.get(n, "#999999") for n in names]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(labels, means, yerr=stds, capsize=6, color=colors, alpha=0.9)
    ax.set_ylabel(f"Cross-validation {metric.upper()} (±1 std)")
    ax.set_title(f"Cross-validation {metric.upper()} comparison")
    ax.tick_params(axis="x", rotation=20)
    for i, m in enumerate(means):
        ax.text(i, m, f"{m:.4f}", ha="center", va="bottom", fontsize=9)
    out = filename or f"08_baseline_cv_{metric}.png"
    return _save(fig, out)


def fig_knn_sensitivity(knn_df: pd.DataFrame) -> Path:
    """Mean CV RMSE vs n_neighbors for each weighting scheme (euclidean metric)."""
    euclid = knn_df[knn_df["metric"] == "euclidean"]
    fig, ax = plt.subplots(figsize=(7, 5))
    styles = {"uniform": ("-", "o"), "distance": ("--", "s")}
    colors = {"uniform": "#4C72B0", "distance": "#DD8452"}
    for weight, (ls, mk) in styles.items():
        sub = euclid[euclid["weights"] == weight].sort_values("n_neighbors")
        ax.plot(sub["n_neighbors"], sub["mean_rmse"], ls, marker=mk,
                label=f"weight={weight}", color=colors[weight])
    ax.set_xlabel("n_neighbors")
    ax.set_ylabel("Mean CV RMSE")
    ax.set_title("kNN hyperparameter sensitivity (euclidean)")
    ax.legend()
    ax.grid(True)
    return _save(fig, "09_knn_sensitivity.png")


def fig_tree_train_val(tree_df: pd.DataFrame) -> Path:
    """Train vs validation RMSE across max_depth (fixed shallow split/leaf)."""
    fixed = tree_df[(tree_df["min_samples_split"] == 2) & (tree_df["min_samples_leaf"] == 1)]
    depths = []
    for d in fixed["max_depth"]:
        depths.append("None" if pd.isna(d) else int(d))

    fig, ax = plt.subplots(figsize=(7, 5))
    x = list(range(len(fixed)))
    ax.plot(x, fixed["mean_train_rmse"], "-o", color="#C44E52", label="train RMSE")
    ax.plot(x, fixed["mean_rmse"], "-o", color="#4C72B0", label="validation RMSE")
    ax.set_xticks(x)
    ax.set_xticklabels(depths)
    ax.set_xlabel("max_depth")
    ax.set_ylabel("RMSE")
    ax.set_title("Decision Tree: train vs validation performance")
    ax.legend()
    ax.grid(True)
    return _save(fig, "10_tree_train_val.png")


def fig_catboost_sensitivity(cb_df: pd.DataFrame) -> Path:
    """Mean CV RMSE vs depth, one line per (iterations, learning_rate) combo."""
    fig, ax = plt.subplots(figsize=(7, 5))
    combos = cb_df[["iterations", "learning_rate"]].drop_duplicates().sort_values(
        ["iterations", "learning_rate"]
    )
    markers = ["o", "s", "^", "D"]
    for i, (_, row) in enumerate(combos.iterrows()):
        it, lr = int(row["iterations"]), row["learning_rate"]
        sub = cb_df[(cb_df["iterations"] == it) & (cb_df["learning_rate"] == lr)]
        sub = sub.sort_values("depth")
        ax.plot(sub["depth"], sub["mean_rmse"], marker=markers[i % len(markers)],
                label=f"iter={it}, lr={lr}")
    ax.set_xlabel("depth")
    ax.set_ylabel("Mean CV RMSE")
    ax.set_title("CatBoost hyperparameter sensitivity")
    ax.legend()
    ax.grid(True)
    return _save(fig, "13_catboost_sensitivity.png")


def fig_catboost_train_val(train_rmse, val_rmse) -> Path:
    """Learning curve: train vs validation RMSE across boosting iterations."""
    fig, ax = plt.subplots(figsize=(7, 5))
    iters = list(range(1, len(train_rmse) + 1))
    ax.plot(iters, train_rmse, color="#C44E52", label="train RMSE")
    ax.plot(iters, val_rmse, color="#4C72B0", label="validation RMSE")
    ax.set_xlabel("Boosting iteration")
    ax.set_ylabel("RMSE")
    ax.set_title("CatBoost: train vs validation performance (fold 0)")
    ax.legend()
    ax.grid(True)
    return _save(fig, "14_catboost_train_val.png")


# ---------------------------------------------------------------------------
# Phase 5 — final hold-out / error-analysis figures
# ---------------------------------------------------------------------------
def fig_test_metric(results: dict, metric: str, filename: str) -> Path:
    """Bar chart of the FINAL hold-out metric (no error bars — single test set)."""
    metric = metric.lower()
    names = list(results.keys())
    vals = [results[n][f"test_{metric}"] for n in names]
    labels = [MODEL_LABELS.get(n, n) for n in names]
    colors = [MODEL_COLORS.get(n, "#999999") for n in names]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(labels, vals, color=colors, alpha=0.9)
    ax.set_ylabel(f"Final test {metric.upper()}")
    ax.set_title(f"Final hold-out test {metric.upper()} comparison")
    ax.tick_params(axis="x", rotation=20)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    return _save(fig, filename)


def fig_runtime_comparison(results: dict, filename: str = "16_runtime_comparison.png") -> Path:
    """Grouped bar: model fit time and test prediction time (log scale)."""
    names = list(results.keys())
    labels = [MODEL_LABELS.get(n, n) for n in names]
    fit_times = [results[n]["times"]["fit"] for n in names]
    pred_times = [results[n]["times"]["test_predict"] for n in names]
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, fit_times, w, label="fit (train)", color="#4C72B0")
    ax.bar(x + w / 2, pred_times, w, label="predict (test)", color="#DD8452")
    ax.set_yscale("log")
    ax.set_ylabel("Time (s, log scale)")
    ax.set_title("Final training vs test prediction time")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
    ax.legend()
    return _save(fig, filename)


def fig_actual_vs_pred(y_true, y_pred, filename: str = "17_actual_vs_pred.png") -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(y_true, y_pred, s=5, alpha=0.35, color="#4C72B0")
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="perfect")
    ax.set_xlabel("Actual log1p(total ratings)")
    ax.set_ylabel("CatBoost predicted")
    ax.set_title("CatBoost: actual vs predicted (hold-out test)")
    ax.legend()
    return _save(fig, filename)


def fig_residual_distribution(residuals, filename: str = "18_residual_distribution.png") -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(residuals, bins=60, color="#55A868")
    ax.set_xlabel("Residual (predicted − actual, log scale)")
    ax.set_ylabel("Count")
    ax.set_title("CatBoost residual distribution (hold-out test)")
    return _save(fig, filename)


def fig_case_comparison(cases_df: pd.DataFrame, filename: str = "19_case_comparison.png") -> Path:
    """Grouped bar of |error| per model for the selected good+bad cases."""
    models = ["linear", "knn", "tree", "catboost"]
    labels = [MODEL_LABELS[m] for m in models]
    case_labels = [f"{r['name'][:18]} ({r['appid']})" for _, r in cases_df.iterrows()]
    x = np.arange(len(cases_df))
    w = 0.2
    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(cases_df)), 5))
    for j, m in enumerate(models):
        vals = cases_df[f"{m}_abs_error"].to_numpy()
        ax.bar(x + (j - 1.5) * w, vals, w, label=labels[j], color=MODEL_COLORS[m])
    ax.set_xticks(x)
    ax.set_xticklabels(case_labels, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("Absolute error (log target)")
    ax.set_title("Good vs bad cases: per-model absolute error")
    ax.legend()
    return _save(fig, filename)


def fig_error_by_group(subgroup_df: pd.DataFrame, group: str,
                       filename: str = "20_error_by_group.png") -> Path:
    sub = subgroup_df[subgroup_df["group"] == group]
    order = sub.sort_values("catboost_mae")["subgroup"].tolist()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for sg in order:
        r = sub[sub["subgroup"] == sg].iloc[0]
        ax.bar(sg, r["catboost_mae"], color="#C44E52")
        ax.text(sg, r["catboost_mae"], f"n={r['n_test']}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("CatBoost MAE (log target)")
    ax.set_title(f"CatBoost error by {group.replace('_', ' ')}")
    return _save(fig, filename)


def fig_feature_importance(imp_df: pd.DataFrame, top: int = 20,
                           filename: str = "21_feature_importance.png") -> Path:
    top_df = imp_df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.barh(top_df["feature"], top_df["importance"], color="#8172B2")
    ax.set_xlabel("Importance (PredictionValuesChange)")
    ax.set_title(f"CatBoost feature importance (top {top})")
    return _save(fig, filename)
