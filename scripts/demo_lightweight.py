"""Lightweight live-demo path for the ~3.5-minute code demonstration.

Trains CatBoost LIVE with the frozen parameters, then LOADS the saved four-model
benchmark and good/bad cases. It does NOT re-run any hyperparameter search.

    .venv/bin/python scripts/demo_lightweight.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.evaluation import TABLES_DIR, mae, pin_threads, rmse
from src.model_configs import build_final_model
from src.preprocess import SteamPreprocessor, clean_data, load_raw_data, load_split

pin_threads()

BAR = "=" * 78
LINE = "-" * 78


def section(title: str) -> None:
    print(f"\n{BAR}\n{title}\n{LINE}")


def main() -> None:
    print(BAR)
    print("  LIVE CODE DEMO — Predicting Steam Game Popularity with CatBoost")
    print(BAR)

    # --- [1] Frozen hyperparameters -------------------------------------------------
    frozen = json.loads((TABLES_DIR / "frozen_model_configs.json").read_text())
    section("[1] FROZEN CATBOOST HYPERPARAMETERS  (decided before the test set was touched)")
    print("  " + ", ".join(f"{k}={v}" for k, v in frozen["catboost"].items()))

    # --- [2] LIVE raw data preview --------------------------------------------------
    raw = load_raw_data()
    section("[2] LIVE — raw data preview (5 rows)")
    print(raw[["appid", "name", "release_date", "developer", "genres",
               "positive_ratings", "negative_ratings", "price"]]
          .head(5).to_string(index=False))

    # --- [3] LIVE CatBoost train + predict -----------------------------------------
    section("[3] LIVE — train CatBoost + predict test  (runs now, ~15–20 s)")
    df = clean_data(raw)
    train_idx, test_idx = load_split()
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    print(f"  training samples = {len(train_df):,}   hold-out test samples = {len(test_df):,}")
    prep = SteamPreprocessor(kind="catboost").fit(train_df)
    print(f"  native categorical features = {prep.categorical_features}")
    Xtr, Xte = prep.transform(train_df), prep.transform(test_df)
    m = build_final_model("catboost")
    print("  fitting CatBoost (600 iterations, depth 8) ...")
    m.fit(Xtr, train_df["target"].to_numpy(), cat_features=prep.categorical_features)
    pred = m.predict(Xte)
    y = test_df["target"].to_numpy()
    print(f"  >>> LIVE test RMSE = {rmse(y, pred):.4f}     LIVE test MAE = {mae(y, pred):.4f}")

    # --- [4] SAVED four-model benchmark ---------------------------------------------
    section("[4] SAVED — four-model benchmark  (from run_final_evaluation.py)")
    bench = pd.read_csv(TABLES_DIR / "final_benchmark.csv")
    names = {"linear": "Linear", "knn": "kNN", "tree": "Tree", "catboost": "CatBoost"}
    print(f"{'model':<10}{'test RMSE':>10}{'test MAE':>10}{'train(s)':>10}{'predict(s)':>12}")
    for _, r in bench.iterrows():
        tr = f"{r['train_time_s']:.3f}"
        pr = (f"{r['test_predict_time_s']:.3f}" if r["test_predict_time_s"] >= 1
              else f"{r['test_predict_time_s']:.4f}")
        print(f"{names[r['model']]:<10}{r['test_rmse']:>10.4f}{r['test_mae']:>10.4f}"
              f"{tr:>10}{pr:>12}")
    print("  RMSE/MAE are on log1p(total ratings); lower is better. CatBoost is best here.")

    # --- [5] SAVED good cases -------------------------------------------------------
    section("[5] SAVED — good cases (CatBoost far better than kNN)")
    good = pd.read_csv(TABLES_DIR / "good_cases.csv")
    print(f"{'game':<18}{'ratings':>9}{'actual':>8}{'catboost':>10}{'|err|':>7}"
          f"{'kNN':>8}{'|err|':>7}")
    for _, r in good.iterrows():
        print(f"{r['name'][:17]:<18}{int(r['total_ratings']):>9,}{r['target']:>8.2f}"
              f"{r['catboost_pred']:>10.2f}{r['catboost_abs_error']:>7.2f}"
              f"{r['knn_pred']:>8.2f}{r['knn_abs_error']:>7.2f}")
    print("  'actual'/'pred' are log1p(total ratings). CatBoost |err| ~1.3–1.7 vs kNN ~5.1–5.4.")

    # --- [6] SAVED bad cases --------------------------------------------------------
    section("[6] SAVED — bad cases (CatBoost's largest errors)")
    bad = pd.read_csv(TABLES_DIR / "bad_cases.csv")
    # Show the three specified cases, ordered by CatBoost error.
    keep = bad[bad["appid"].isin([578080, 391540, 620980])].sort_values(
        "catboost_abs_error", ascending=False)
    print(f"{'game':<16}{'ratings':>10}{'actual':>8}{'catboost':>10}{'|err|':>7}"
          f"{'base':>5}{'base|err|':>10}  {'winner':<10}")
    for _, r in keep.iterrows():
        base_cols = ["linear_abs_error", "knn_abs_error", "tree_abs_error"]
        best_col = min(base_cols, key=lambda c: r[c])
        best_name = best_col.split("_")[0]
        best_pred = r[f"{best_name}_pred"]
        best_err = r[best_col]
        winner = "CatBoost" if r["catboost_abs_error"] < best_err else best_name
        print(f"{r['name'][:15]:<16}{int(r['total_ratings']):>10,}{r['target']:>8.2f}"
              f"{r['catboost_pred']:>10.2f}{r['catboost_abs_error']:>7.2f}"
              f"{best_name:>5}{best_err:>10.2f}  {winner:<10}")
    print("  All three are unusually popular games; kNN beats CatBoost on Undertale and Beat Saber.")

    # --- [7] What was live vs saved ------------------------------------------------
    section("[7] SUMMARY")
    print("  Sections [2] and [3] executed LIVE just now (raw load + CatBoost fit/predict).")
    print("  Sections [4]-[6] are pre-computed saved results (scripts/run_final_evaluation.py).")
    print("  The full hyperparameter search was NOT re-run in this demo.")


if __name__ == "__main__":
    main()
