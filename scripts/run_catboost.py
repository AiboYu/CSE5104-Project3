"""Canonical Phase 4 runner: tune CatBoost with the fixed 5-fold CV, then build
the four-model comparison from *saved* Phase 3 results (never re-entered by hand).

    .venv/bin/python scripts/run_catboost.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.catboost_model import _make_model, learning_curve, run_catboost
from src.evaluation import (
    TABLES_DIR,
    fig_catboost_sensitivity,
    fig_catboost_train_val,
    fig_cv_comparison,
    pin_threads,
    save_json,
)
from src.preprocess import clean_data, load_cv_folds, load_raw_data, load_split


def main() -> None:
    pin_threads()

    df = clean_data(load_raw_data())
    train_idx, test_idx = load_split()
    folds = load_cv_folds()
    train_df = df.iloc[train_idx]
    assert len(train_idx) == 21660 and len(test_idx) == 5415 and len(folds) == 5

    # --- CatBoost tuning + CV ---
    summary, cb_df = run_catboost(train_df, folds)
    save_json(summary, "catboost_cv_results.json")
    cb_df.to_csv(TABLES_DIR / "catboost_search.csv", index=False)

    # Boosting-mode verification (explicitly set Plain; confirm resolved value)
    best_model = _make_model(**summary["best_params"])
    tr_curve, va_curve = learning_curve(best_model, train_df, folds[0])
    fig_catboost_train_val(tr_curve, va_curve)
    fig_catboost_sensitivity(cb_df)

    # --- Four-model comparison, loaded from saved Phase 3 results ---
    baseline = json.loads((TABLES_DIR / "baseline_cv_results.json").read_text())
    results = {**baseline, "catboost": summary}
    save_json(results, "four_model_cv_results.json")
    fig_cv_comparison(results, "rmse", filename="11_four_model_cv_rmse.png")
    fig_cv_comparison(results, "mae", filename="12_four_model_cv_mae.png")

    # --- Percentage differences (CatBoost vs each baseline & strongest) ---
    cat_rmse = summary["mean_rmse"]
    strongest_name = min(baseline, key=lambda n: baseline[n]["mean_rmse"])
    strongest_rmse = baseline[strongest_name]["mean_rmse"]
    comparison = {
        "catboost_rmse": cat_rmse,
        "strongest_baseline": strongest_name,
        "strongest_baseline_rmse": strongest_rmse,
        "pct_vs_baseline": {},
    }
    for name in ("linear", "knn", "tree"):
        b_rmse = baseline[name]["mean_rmse"]
        comparison["pct_vs_baseline"][name] = round((b_rmse - cat_rmse) / b_rmse * 100, 3)
    comparison["pct_vs_strongest"] = round((strongest_rmse - cat_rmse) / strongest_rmse * 100, 3)
    save_json(comparison, "four_model_percent_differences.json")

    print("\n=== CatBoost (cross-validation, NOT hold-out test) ===")
    print("best params:", summary["best_params"])
    print(f"  RMSE {summary['mean_rmse']:.4f} ± {summary['std_rmse']:.4f}  "
          f"folds={[round(x, 4) for x in summary['folds_rmse']]}")
    print(f"  MAE  {summary['mean_mae']:.4f} ± {summary['std_mae']:.4f}  "
          f"folds={[round(x, 4) for x in summary['folds_mae']]}")
    print(f"  search={summary['search_time']:.1f}s  preprocess={summary['final_preprocess_time']:.3f}s  "
          f"train={summary['final_train_time']:.3f}s  predict={summary['final_predict_time']:.3f}s")

    print("\n=== Four-model CV RMSE (loaded from saved outputs) ===")
    for name in ("linear", "knn", "tree", "catboost"):
        r = results[name]
        print(f"  {name:<8} RMSE {r['mean_rmse']:.4f} ± {r['std_rmse']:.4f}   "
              f"MAE {r['mean_mae']:.4f} ± {r['std_mae']:.4f}")

    print("\n=== CatBoost % improvement (positive = better) ===")
    for name, pct in comparison["pct_vs_baseline"].items():
        print(f"  vs {name:<7} {pct:+.2f}%")
    print(f"  vs strongest ({strongest_name}): {comparison['pct_vs_strongest']:+.2f}%")


if __name__ == "__main__":
    main()
