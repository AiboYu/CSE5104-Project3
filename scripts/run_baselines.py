"""Canonical Phase 3 runner: train + tune the three course baselines.

Loads the *approved* split/folds (does not regenerate), runs CV tuning, and
saves machine-readable results + figures. Run from the project root:

    .venv/bin/python scripts/run_baselines.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines import run_all_baselines
from src.evaluation import (
    TABLES_DIR,
    fig_cv_comparison,
    fig_knn_sensitivity,
    fig_tree_train_val,
    save_json,
)
from src.preprocess import clean_data, load_cv_folds, load_raw_data, load_split


def main() -> None:
    df = clean_data(load_raw_data())
    train_idx, test_idx = load_split()
    folds = load_cv_folds()
    train_df = df.iloc[train_idx]

    # Sanity: approved split/folds preserved.
    assert len(train_idx) == 21660 and len(test_idx) == 5415
    assert len(folds) == 5

    results, knn_df, tree_df = run_all_baselines(train_df, folds)

    save_json(results, "baseline_cv_results.json")
    knn_df.to_csv(TABLES_DIR / "knn_search.csv", index=False)
    tree_df.to_csv(TABLES_DIR / "tree_search.csv", index=False)

    fig_cv_comparison(results, "rmse")
    fig_cv_comparison(results, "mae")
    fig_knn_sensitivity(knn_df)
    fig_tree_train_val(tree_df)

    print("\n=== SUMMARY (cross-validation, NOT hold-out test) ===")
    for name in ("linear", "knn", "tree"):
        r = results[name]
        print(f"\n{name}: best={r['best_params']}")
        print(f"  RMSE {r['mean_rmse']:.4f} ± {r['std_rmse']:.4f}  "
              f"folds={[round(x, 4) for x in r['folds_rmse']]}")
        print(f"  MAE  {r['mean_mae']:.4f} ± {r['std_mae']:.4f}  "
              f"folds={[round(x, 4) for x in r['folds_mae']]}")
        print(f"  search={r['search_time']:.2f}s  "
              f"final preprocess={r['final_preprocess_time']:.3f}s  "
              f"train={r['final_train_time']:.3f}s  predict={r['final_predict_time']:.3f}s")


if __name__ == "__main__":
    main()
