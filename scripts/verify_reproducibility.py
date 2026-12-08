"""Phase 6 reproducibility + integrity verification.

Recalculates every reported metric from the saved artifacts and re-fits the frozen
models once (clean-process check), comparing against the saved results without
overwriting them. Also regenerates the good/bad case CSVs with the enhanced
best-baseline columns.

    .venv/bin/python scripts/verify_reproducibility.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.error_analysis import select_bad_cases, select_good_cases
from src.evaluation import TABLES_DIR, mae, pin_threads, rmse
from src.final_evaluation import evaluate_final
from src.model_configs import FROZEN_PARAMS, MODEL_ORDER
from src.preprocess import clean_data, load_cv_folds, load_raw_data, load_split

TOL = 1e-6
ok = True


def check(label: str, passed: bool, detail: str = "") -> None:
    global ok
    ok = ok and passed
    print(f"  [{'PASS' if passed else 'FAIL'}] {label} {detail}")


def main() -> None:
    pin_threads()
    print("=== 1. Dataset + split integrity ===")
    raw = load_raw_data()
    check("raw rows == 27075", len(raw) == 27075, f"(n={len(raw)})")
    train_idx, test_idx = load_split()
    check("train == 21660", len(train_idx) == 21660, f"(n={len(train_idx)})")
    check("test == 5415", len(test_idx) == 5415, f"(n={len(test_idx)})")
    check("no train/test overlap", len(set(train_idx) & set(test_idx)) == 0)
    folds = load_cv_folds()
    check("5 CV folds", len(folds) == 5)
    check("fold val sizes == 4332", all(len(f["val_index"]) == 4332 for f in folds))

    print("\n=== 2. Frozen configs unchanged ===")
    frozen = json.loads((TABLES_DIR / "frozen_model_configs.json").read_text())
    for name in MODEL_ORDER:
        check(f"frozen[{name}] matches spec", frozen[name] == FROZEN_PARAMS[name])

    print("\n=== 3. Metrics recalculated from saved predictions ===")
    pred_df = pd.read_csv(TABLES_DIR / "test_predictions.csv")
    bench = pd.read_csv(TABLES_DIR / "final_benchmark.csv").set_index("model")
    check("5,415 test predictions", len(pred_df) == 5415)
    y = pred_df["target"].to_numpy()
    recalc = {}
    for name in MODEL_ORDER:
        p = pred_df[f"{name}_pred"].to_numpy()
        check(f"{name} predictions finite", np.isfinite(p).all())
        r, m = rmse(y, p), mae(y, p)
        recalc[name] = (r, m)
        check(f"{name} RMSE {r:.4f} == saved {bench.loc[name, 'test_rmse']:.4f}",
              abs(r - bench.loc[name, "test_rmse"]) < TOL)
        check(f"{name} MAE {m:.4f} == saved {bench.loc[name, 'test_mae']:.4f}",
              abs(m - bench.loc[name, "test_mae"]) < TOL)

    print("\n=== 4. Percentage improvements recalculated ===")
    cat_rmse = recalc["catboost"][0]
    saved_pct = json.loads((TABLES_DIR / "final_percent_differences.json").read_text())
    for b in ("linear", "knn", "tree"):
        pct = (recalc[b][0] - cat_rmse) / recalc[b][0] * 100
        check(f"pct vs {b} {pct:+.2f}% == saved {saved_pct['pct_vs_baseline'][b]:+.2f}%",
              abs(pct - saved_pct["pct_vs_baseline"][b]) < 1e-3)

    print("\n=== 5. Clean-process re-fit (frozen configs, repeats=1) ===")
    df = clean_data(raw)
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    results = evaluate_final(train_df, test_df, repeats=1)
    for name in MODEL_ORDER:
        check(f"{name} re-fit RMSE {results[name]['test_rmse']:.4f} == saved",
              abs(results[name]["test_rmse"] - bench.loc[name, "test_rmse"]) < TOL)

    print("\n=== 6. Regenerate good/bad case CSVs (enhanced) ===")
    good = select_good_cases(test_df, results, n=3)
    bad = select_bad_cases(test_df, results, n=5)
    good.to_csv(TABLES_DIR / "good_cases.csv", index=False)
    bad.to_csv(TABLES_DIR / "bad_cases.csv", index=False)
    check("good_cases has 4-model preds/errors", all(
        f"{m}_pred" in good.columns and f"{m}_abs_error" in good.columns for m in MODEL_ORDER))
    check("bad_cases has best_baseline + margin", "best_baseline" in bad.columns
          and "catboost_minus_best_baseline" in bad.columns)

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED — see above"))


if __name__ == "__main__":
    main()
