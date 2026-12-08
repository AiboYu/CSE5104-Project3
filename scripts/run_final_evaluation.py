"""Canonical Phase 5 runner: final hold-out evaluation + benchmarking + analysis.

Freezes the model configs first, then (and only then) fits each model on the
training partition and evaluates on the 5,415 hold-out test samples. Saves all
machine-readable results and figures.

    .venv/bin/python scripts/run_final_evaluation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.error_analysis import (
    catboost_feature_importance,
    select_bad_cases,
    select_good_cases,
    subgroup_errors,
)
from src.evaluation import (
    TABLES_DIR,
    fig_actual_vs_pred,
    fig_case_comparison,
    fig_error_by_group,
    fig_feature_importance,
    fig_residual_distribution,
    fig_runtime_comparison,
    fig_test_metric,
    save_json,
)
from src.final_evaluation import build_predictions_df, evaluate_final
from src.model_configs import FROZEN_PARAMS, MODEL_ORDER
from src.preprocess import clean_data, load_raw_data, load_split


def main() -> None:
    # 1. Freeze configs BEFORE touching the test set.
    (TABLES_DIR / "frozen_model_configs.json").write_text(
        json.dumps(FROZEN_PARAMS, indent=2))

    # 2. Load data + approved split.
    df = clean_data(load_raw_data())
    train_idx, test_idx = load_split()
    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]
    assert len(train_df) == 21660 and len(test_df) == 5415

    # 3. Final hold-out evaluation (repeats=3, median timings).
    results = evaluate_final(train_df, test_df, repeats=3)

    # 4. Predictions / residuals for every test sample and every model.
    pred_df = build_predictions_df(test_df, results)
    pred_df.to_csv(TABLES_DIR / "test_predictions.csv", index=False)

    # 5. Good / bad cases + subgroups + feature importance.
    good = select_good_cases(test_df, results, n=3)
    bad = select_bad_cases(test_df, results, n=5)
    good.to_csv(TABLES_DIR / "good_cases.csv", index=False)
    bad.to_csv(TABLES_DIR / "bad_cases.csv", index=False)

    sub = subgroup_errors(train_df, test_df, results)
    sub.to_csv(TABLES_DIR / "subgroup_errors.csv", index=False)

    imp = catboost_feature_importance(results)
    imp.to_csv(TABLES_DIR / "catboost_feature_importance.csv", index=False)

    # 6. Benchmark table (CV from saved Phase 3/4 results, test from this run).
    cv = json.loads((TABLES_DIR / "four_model_cv_results.json").read_text())
    bench_rows = []
    for name in MODEL_ORDER:
        bench_rows.append({
            "model": name,
            "hyperparameters": json.dumps(FROZEN_PARAMS[name]),
            "cv_rmse": cv[name]["mean_rmse"],
            "cv_mae": cv[name]["mean_mae"],
            "test_rmse": results[name]["test_rmse"],
            "test_mae": results[name]["test_mae"],
            "train_time_s": results[name]["times"]["fit"],
            "test_predict_time_s": results[name]["times"]["test_predict"],
            "preprocess_time_s": results[name]["times"]["preprocess"],
            "search_time_s": cv[name]["search_time"],
        })
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(TABLES_DIR / "final_benchmark.csv", index=False)

    # Percentage differences (test RMSE, positive = CatBoost better).
    cat_rmse = results["catboost"]["test_rmse"]
    pct = {}
    for b in ("linear", "knn", "tree"):
        pct[b] = round((results[b]["test_rmse"] - cat_rmse) / results[b]["test_rmse"] * 100, 3)
    strongest = min(("linear", "knn", "tree"), key=lambda b: results[b]["test_rmse"])
    pct["strongest"] = round((results[strongest]["test_rmse"] - cat_rmse) / results[strongest]["test_rmse"] * 100, 3)
    save_json({"catboost_test_rmse": cat_rmse, "strongest_baseline": strongest,
               "pct_vs_baseline": pct}, "final_percent_differences.json")

    # 7. Figures.
    fig_test_metric(results, "rmse", "15_final_test_rmse.png")
    fig_test_metric(results, "mae", "15_final_test_mae.png")
    fig_runtime_comparison(results)
    y_true = test_df["target"].to_numpy()
    fig_actual_vs_pred(y_true, results["catboost"]["pred"])
    fig_residual_distribution(results["catboost"]["pred"] - y_true)
    fig_case_comparison(pd.concat([good, bad], ignore_index=True))
    fig_error_by_group(sub, "developer_rarity", "20a_error_by_developer_rarity.png")
    fig_error_by_group(sub, "popularity", "20b_error_by_popularity.png")
    fig_feature_importance(imp)

    # 8. Summary.
    print("\n=== FINAL HOLD-OUT RESULTS (test set, first access) ===")
    for name in MODEL_ORDER:
        r = results[name]
        print(f"{name:<8} test RMSE {r['test_rmse']:.4f}   test MAE {r['test_mae']:.4f}   "
              f"train {r['times']['fit']:.3f}s  predict {r['times']['test_predict']:.4f}s")
    print("\nCatBoost % improvement on test RMSE:")
    for b, v in pct.items():
        print(f"  vs {b:<9} {v:+.2f}%")
    print("\nGood cases:", good[["name", "appid"]].to_dict("records"))
    print("Bad cases:", bad[["name", "appid"]].to_dict("records"))


if __name__ == "__main__":
    main()
