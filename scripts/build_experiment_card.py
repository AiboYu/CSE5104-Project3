"""Build the one-page Experiment Card (Part C) as a PDF + high-res PNG preview.

Loads verified results from results/tables/ (never re-entered by hand), asserts
them against the known values, and draws a US-Letter portrait card. Text is
manually wrapped (no matplotlib auto-wrap, which would run to the page edge).

    .venv/bin/python scripts/build_experiment_card.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
OUT_PDF = PROJECT_ROOT / "results" / "experiment_card.pdf"
OUT_PNG = PROJECT_ROOT / "results" / "experiment_card_preview.png"

NAVY = "#1F3864"
BLUE = "#4472C4"
MUTED = "#8FAADC"
LIGHT_BLUE = "#D9E2F3"
GRAY = "#3B3B3B"
LIGHT_GRAY = "#F3F5F8"

MODEL_ORDER = ["linear", "knn", "tree", "catboost"]
MODEL_SHORT = {"linear": "Linear", "knn": "kNN", "tree": "Tree", "catboost": "CatBoost"}
MODEL_LABELS = {
    "linear": "Linear Regression",
    "knn": "k-Nearest Neighbors Regression",
    "tree": "Decision Tree Regression",
    "catboost": "CatBoost Regression",
}


def fmt_time(v: float) -> str:
    return f"{v:.3f}" if v >= 1 else f"{v:.4f}"


def load_and_verify():
    bench = pd.read_csv(TABLES_DIR / "final_benchmark.csv").set_index("model")
    ref = {
        "linear": (1.5279, 1.1440, 0.020, 0.0008),
        "knn": (1.4316, 1.0709, 0.002, 3.085),
        "tree": (1.4604, 1.1056, 0.057, 0.0011),
        "catboost": (1.2299, 0.9366, 16.803, 0.0048),
    }
    for m, (rmse, mae, tr, pr) in ref.items():
        assert abs(bench.loc[m, "test_rmse"] - rmse) < 5e-4, m
        assert abs(bench.loc[m, "test_mae"] - mae) < 5e-4, m
        assert abs(bench.loc[m, "train_time_s"] - tr) < 5e-3, m
        assert abs(bench.loc[m, "test_predict_time_s"] - pr) < 5e-4, m

    sub = pd.read_csv(TABLES_DIR / "subgroup_errors.csv")
    pop = sub[sub["group"] == "popularity"].set_index("subgroup")["catboost_mae"].to_dict()
    assert set(pop) == {"low", "mid", "high"}
    return bench, pop


def section_header(ax, x, y, text):
    """Section heading with a divider rule placed *below* the text."""
    ax.text(x, y, text, fontsize=11.5, fontweight="bold", color=NAVY, ha="left", va="top")
    ax.plot([x, x + 1.2], [y - 0.24, y - 0.24], color=BLUE, lw=1.4, clip_on=False)


def build() -> None:
    bench, pop = load_and_verify()

    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 8.5)
    ax.set_ylim(0, 11)
    ax.axis("off")
    ax.patch.set_visible(False)

    # ---- Title block ----
    ax.text(4.25, 10.72, "Predicting Steam Game Popularity Using CatBoost",
            ha="center", va="top", fontsize=19, fontweight="bold", color=NAVY)
    ax.text(4.25, 10.30, "CSE 5104 — Project 3 Experiment Card",
            ha="center", va="top", fontsize=12.5, color=GRAY)
    ax.text(4.25, 9.98, "Group Members: Aibo Yu and Nina Chen",
            ha="center", va="top", fontsize=10.5, color=GRAY)

    # ---- Section 1: Dataset & Setup ----
    section_header(ax, 0.65, 9.50, "1.  DATASET & SETUP")
    setup_lines = [
        "Dataset: Nik Davis's Steam Store Games (Kaggle, May 2019) — "
        "27,075 games, 18 raw columns (CC BY 4.0).",
        "Target:  log1p(positive_ratings + negative_ratings)  —  total ratings "
        "used as a proxy for historical popularity.",
        "Model inputs: 65 features after preprocessing (numeric + multi-hot "
        "genres/categories/platforms + developer/publisher).",
        "Split: 21,660 train (80%) / 5,415 hold-out test (20%); 5-fold CV on "
        "training data only for tuning.",
        "Leakage control: excluded positive/negative_ratings, owners, "
        "average/median_playtime, appid, name, steamspy_tags.",
    ]
    y = 9.12
    for line in setup_lines:
        ax.text(0.85, y, "•  " + line, fontsize=8.6, color="#222222", ha="left", va="top")
        y -= 0.30

    # ---- Section 2: Benchmark table ----
    section_header(ax, 0.65, 7.56, "2.  BENCHMARK COMPARISON (hold-out test, n = 5,415)")
    cols = ["Model", "Test RMSE", "Test MAE", "Train time (s)", "Predict time (s)"]
    col_x = [0.90, 3.25, 4.50, 5.78, 7.08]
    table_left, table_w = 0.65, 7.2
    table_top = 7.18
    row_h = 0.35
    header_y0 = table_top - row_h  # 6.83

    # header row
    ax.add_patch(plt.Rectangle((table_left, header_y0), table_w, row_h, color=NAVY, zorder=1))
    for cx, c in zip(col_x, cols):
        ax.text(cx, header_y0 + row_h / 2, c, color="white", fontsize=8.6,
                fontweight="bold", ha="center", va="center", zorder=2)

    # data rows
    for i, m in enumerate(MODEL_ORDER):
        y0 = header_y0 - row_h * (i + 1)
        is_best = (m == "catboost")
        if is_best:
            ax.add_patch(plt.Rectangle((table_left, y0), table_w, row_h, color=LIGHT_BLUE, zorder=1))
        else:
            color = LIGHT_GRAY if i % 2 == 0 else "white"
            ax.add_patch(plt.Rectangle((table_left, y0), table_w, row_h, color=color, zorder=1))
        vals = [
            MODEL_LABELS[m],
            f"{bench.loc[m, 'test_rmse']:.4f}",
            f"{bench.loc[m, 'test_mae']:.4f}",
            f"{bench.loc[m, 'train_time_s']:.3f}",
            fmt_time(bench.loc[m, "test_predict_time_s"]),
        ]
        for cx, v, j in zip(col_x, vals, range(len(vals))):
            ha = "left" if j == 0 else "center"
            emphasize = is_best and j in (0, 1, 2)
            txt_color = NAVY if (is_best and j in (0, 1, 2)) else "#111111"
            ax.text(cx, y0 + row_h / 2, v, ha=ha, va="center",
                    fontsize=9, color=txt_color,
                    fontweight="bold" if emphasize else "normal", zorder=2)

    # runtime methodology note (below the table, above the charts)
    ax.text(0.85, 5.16,
            "RMSE/MAE on the log-transformed target (lower is better). Runtimes are "
            "medians of 3 repeats (Apple M2 Pro, threads pinned to 1).",
            fontsize=7.6, color=GRAY, ha="left", va="top")
    ax.text(0.85, 5.02,
            "Fit and prediction times exclude preprocessing and hyperparameter search.",
            fontsize=7.6, color=GRAY, ha="left", va="top")

    # ---- Two compact visualizations ----
    ax1 = fig.add_axes([0.076, 0.296, 0.40, 0.123])
    ax2 = fig.add_axes([0.524, 0.296, 0.40, 0.123])
    for a in (ax1, ax2):
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.tick_params(labelsize=7)

    names = [MODEL_SHORT[m] for m in MODEL_ORDER]
    rmse = [bench.loc[m, "test_rmse"] for m in MODEL_ORDER]
    colors = [MUTED, MUTED, MUTED, BLUE]
    bars = ax1.bar(names, rmse, color=colors)
    for b, v in zip(bars, rmse):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=7)
    ax1.set_ylabel("Test RMSE", fontsize=8)
    ax1.set_title("Final test RMSE (lower is better)", fontsize=8.5, color=NAVY, fontweight="bold")
    ax1.set_ylim(0, 1.70)  # zero-based y-axis

    order = ["low", "mid", "high"]
    mae = [pop[k] for k in order]
    bars2 = ax2.bar(order, mae, color=[MUTED, MUTED, BLUE])
    for b, v in zip(bars2, mae):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}",
                 ha="center", va="bottom", fontsize=7)
    ax2.set_xlabel("Popularity group", fontsize=8)
    ax2.set_ylabel("CatBoost MAE", fontsize=8)
    ax2.set_title("CatBoost MAE by popularity group", fontsize=8.5, color=NAVY, fontweight="bold")
    ax2.set_ylim(0, 2.15)

    # ---- Section 3: Key Analytical Takeaways (manually wrapped) ----
    section_header(ax, 0.65, 3.02, "3.  KEY ANALYTICAL TAKEAWAYS")
    takeaways = [
        ["CatBoost achieved the lowest hold-out RMSE (1.2299) and MAE (0.9366), reducing RMSE by ~14.09%",
         "vs. the strongest baseline (k-NN)."],
        ["CatBoost requires substantially more training time (~16.8 s vs. <0.06 s baselines) but has fast",
         "inference (0.0048 s); timings exclude preprocessing."],
        ["Highly popular games (top 5%: MAE 1.91 vs 0.87 mid) and games from rare developers/publishers",
         "remain hard to predict — e.g. PUBG (983k ratings) was under-predicted by ~7.5 log-units."],
        ["Historical rating counts are an imperfect popularity proxy; the May 2019 snapshot supports no",
         "claims about future sales or current popularity."],
    ]
    y = 2.66
    for lines in takeaways:
        ax.text(0.85, y, "•  " + lines[0], fontsize=8.6, color="#222222", ha="left", va="top")
        y -= 0.155
        ax.text(1.00, y, lines[1], fontsize=8.6, color="#222222", ha="left", va="top")
        y -= 0.29

    # ---- Footer ----
    ax.text(0.65, 0.70, "Data: Nik Davis, Steam Store Games (Kaggle, May 2019), CC BY 4.0.",
            fontsize=7, color=GRAY, ha="left", va="top")
    ax.text(0.65, 0.50,
            "GenAI disclosure: ChatGPT and Claude Code (DeepSeek) were used to assist with project planning, coding, documentation, and analysis.",
            fontsize=7, color=GRAY, ha="left", va="top")

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print("wrote", OUT_PDF)
    print("wrote", OUT_PNG)


if __name__ == "__main__":
    build()
