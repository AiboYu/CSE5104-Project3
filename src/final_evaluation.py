"""Final hold-out evaluation and fair runtime benchmarking.

This is the ONLY place the 5,415-sample hold-out test set is accessed. Models use
the frozen configs from src/model_configs.py; preprocessing is fit exclusively on
the training partition. Timing uses time.perf_counter with repeated measurements
(median reported) and pinned BLAS/OpenMP threads.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .evaluation import mae, pin_threads, rmse
from .model_configs import MODEL_KIND, MODEL_ORDER, build_final_model
from .preprocess import SteamPreprocessor


def fit_predict_once(name: str, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Fit preprocessor + model on train, predict test. Returns pred + timings."""
    kind = MODEL_KIND[name]
    prep = SteamPreprocessor(kind=kind)
    model = build_final_model(name)

    t0 = time.perf_counter()
    prep.fit(train_df)
    Xtr = prep.transform(train_df)
    t1 = time.perf_counter()
    Xte = prep.transform(test_df)
    t2 = time.perf_counter()

    y_tr = train_df["target"].to_numpy()
    cat_features = prep.categorical_features if kind == "catboost" else None
    if cat_features is not None:
        model.fit(Xtr, y_tr, cat_features=cat_features)
    else:
        model.fit(Xtr, y_tr)
    t3 = time.perf_counter()
    pred = model.predict(Xte)
    t4 = time.perf_counter()

    times = {
        "preprocess": t1 - t0,          # preprocessor fit + transform(train)
        "test_transform": t2 - t1,      # transform(test)
        "fit": t3 - t2,                 # model.fit (excludes search)
        "test_predict": t4 - t3,        # model.predict on the 5,415 test rows
    }
    return {"name": name, "pred": pred, "times": times,
            "model": model, "prep": prep, "cat_features": cat_features}


def evaluate_final(train_df: pd.DataFrame, test_df: pd.DataFrame,
                   repeats: int = 3) -> dict:
    """Fit each finalized model on train, evaluate on test, median timings."""
    pin_threads()
    results = {}
    for name in MODEL_ORDER:
        times_list = []
        pred = None
        model = None
        prep = None
        for rep in range(repeats):
            r = fit_predict_once(name, train_df, test_df)
            times_list.append(r["times"])
            if rep == 0:
                pred, model, prep = r["pred"], r["model"], r["prep"]
        median_times = {
            k: float(np.median([t[k] for t in times_list])) for k in times_list[0]
        }
        y_true = test_df["target"].to_numpy()
        results[name] = {
            "name": name,
            "pred": pred,
            "test_rmse": rmse(y_true, pred),
            "test_mae": mae(y_true, pred),
            "times": median_times,
            "model": model,
            "prep": prep,
            "cat_features": prep.categorical_features if MODEL_KIND[name] == "catboost" else None,
        }
    return results


def build_predictions_df(test_df: pd.DataFrame, results: dict) -> pd.DataFrame:
    """One row per test game: metadata, actual target, per-model pred + residual."""
    df = pd.DataFrame({
        "appid": test_df["appid"].to_numpy(),
        "name": test_df["name"].to_numpy(),
        "total_ratings": (test_df["positive_ratings"] + test_df["negative_ratings"]).to_numpy(),
        "target": test_df["target"].to_numpy(),
    })
    for name in MODEL_ORDER:
        pred = results[name]["pred"]
        df[f"{name}_pred"] = pred
        df[f"{name}_residual"] = pred - df["target"].to_numpy()
    return df
