"""Error / failure-mode analysis on the final hold-out predictions.

Good/bad cases are selected with documented, reproducible criteria. Subgroup
error metrics use training-derived boundaries. No model is retuned here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import mae, rmse
from .model_configs import MODEL_ORDER

STRONGEST_BASELINE = "knn"  # lowest CV RMSE among baselines (Phase 3)
BASELINES = ["linear", "knn", "tree"]


def _case_frame(test_df: pd.DataFrame, results: dict, indices: np.ndarray) -> pd.DataFrame:
    y = test_df["target"].to_numpy()
    rows = []
    for i in indices:
        row = {
            "appid": int(test_df["appid"].iloc[i]),
            "name": test_df["name"].iloc[i],
            "total_ratings": int(test_df["positive_ratings"].iloc[i]
                                 + test_df["negative_ratings"].iloc[i]),
            "target": float(y[i]),
            "price": float(test_df["price"].iloc[i]),
            "developer": test_df["developer"].iloc[i],
            "publisher": test_df["publisher"].iloc[i],
            "game_age_days": int(test_df["game_age"].iloc[i]),
            "genres": test_df["genres"].iloc[i],
        }
        for m in MODEL_ORDER:
            p = results[m]["pred"][i]
            row[f"{m}_pred"] = float(p)
            row[f"{m}_abs_error"] = float(abs(p - y[i]))
        rows.append(row)
    return pd.DataFrame(rows)


def select_good_cases(test_df: pd.DataFrame, results: dict, n: int = 3):
    """Games where CatBoost beats the strongest baseline (kNN) by the largest margin.

    Criterion: sort by (kNN |error| - CatBoost |error|) descending.
    """
    y = test_df["target"].to_numpy()
    cat_err = np.abs(results["catboost"]["pred"] - y)
    base_err = np.abs(results[STRONGEST_BASELINE]["pred"] - y)
    improvement = base_err - cat_err
    idx = np.argsort(-improvement)[:n]
    return _case_frame(test_df, results, idx)


def select_bad_cases(test_df: pd.DataFrame, results: dict, n: int = 5):
    """Games where CatBoost has the largest absolute error.

    Reports the best baseline and the margin by which it beats CatBoost, so a
    genuine win (margin clearly > 0) can be distinguished from an approximate tie.
    """
    y = test_df["target"].to_numpy()
    cat_err = np.abs(results["catboost"]["pred"] - y)
    idx = np.argsort(-cat_err)[:n]
    df = _case_frame(test_df, results, idx)
    best_baseline, margins, beats = [], [], []
    for i in idx:
        cat_e = abs(results["catboost"]["pred"][i] - y[i])
        base_errs = {b: abs(results[b]["pred"][i] - y[i]) for b in BASELINES}
        best = min(base_errs, key=base_errs.get)
        margin = cat_e - base_errs[best]  # positive = CatBoost worse than best baseline
        best_baseline.append(best)
        margins.append(round(float(margin), 4))
        beats.append(bool(margin > 0))
    df["best_baseline"] = best_baseline
    df["catboost_minus_best_baseline"] = margins
    df["baseline_beats_catboost"] = beats
    return df


def subgroup_errors(train_df: pd.DataFrame, test_df: pd.DataFrame, results: dict) -> pd.DataFrame:
    """CatBoost MAE/RMSE + sample count per subgroup (train-derived boundaries)."""
    y = test_df["target"].to_numpy()
    cat_pred = results["catboost"]["pred"]
    total = test_df["positive_ratings"] + test_df["negative_ratings"]
    total_train = train_df["positive_ratings"] + train_df["negative_ratings"]

    dev_freq = train_df["developer"].value_counts().to_dict()
    pub_freq = train_df["publisher"].value_counts().to_dict()
    pct95, pct25 = total_train.quantile(0.95), total_train.quantile(0.25)
    age25, age75 = train_df["game_age"].quantile(0.25), train_df["game_age"].quantile(0.75)

    groups = {
        "developer_rarity": np.where(
            test_df["developer"].map(dev_freq).fillna(0) <= 5, "rare", "common"),
        "publisher_rarity": np.where(
            test_df["publisher"].map(pub_freq).fillna(0) <= 5, "rare", "common"),
        "popularity": np.where(total >= pct95, "high",
                               np.where(total <= pct25, "low", "mid")),
        "age": np.where(test_df["game_age"] <= age25, "new",
                        np.where(test_df["game_age"] >= age75, "old", "mid")),
        "price": np.where(test_df["price"] == 0, "free", "paid"),
        "developer_missing": np.where(test_df["developer"] == "Unknown", "missing", "known"),
        "publisher_missing": np.where(test_df["publisher"] == "Unknown", "missing", "known"),
    }

    rows = []
    for group, g in groups.items():
        for sub in sorted(set(g)):
            mask = g == sub
            n = int(mask.sum())
            if n == 0:
                continue
            ma, rm = mae(y[mask], cat_pred[mask]), rmse(y[mask], cat_pred[mask])
            rows.append({
                "group": group, "subgroup": sub, "n_test": n,
                "catboost_mae": round(float(ma), 4), "catboost_rmse": round(float(rm), 4),
            })
    return pd.DataFrame(rows)


def catboost_feature_importance(results: dict) -> pd.DataFrame:
    """Top features by CatBoost's built-in PredictionValuesChange importance."""
    model = results["catboost"]["model"]
    prep = results["catboost"]["prep"]
    names = prep.get_feature_names_out()
    imp = model.get_feature_importance()  # default type = PredictionValuesChange
    df = pd.DataFrame({"feature": names, "importance": np.asarray(imp, dtype=float)})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)
