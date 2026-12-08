"""Exploratory data analysis figures for the Steam Game Popularity project.

All plots are computed on the *training partition only* (never the held-out
test set) and saved as presentation-quality PNGs under ``results/figures/``.

Correlations are reported as associations only — no causal claims.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend for scripted generation

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .preprocess import (
    CATEGORICAL_FEATURES,
    FIGURES_DIR,
    MULTILABEL_FEATURES,
    NUMERIC_FEATURES,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110


def _save(fig: plt.Figure, name: str, outdir: Path) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Individual figures
# ---------------------------------------------------------------------------
def fig_rating_distribution(train: pd.DataFrame, outdir: Path = FIGURES_DIR) -> Path:
    total = train["positive_ratings"] + train["negative_ratings"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(total, bins=60, color="#4C72B0")
    ax.set_yscale("log")
    ax.set_xlabel("Total ratings (positive + negative)")
    ax.set_ylabel("Number of games (log scale)")
    ax.set_title("Raw total rating count distribution (training set)")
    return _save(fig, "01_rating_distribution.png", outdir)


def fig_log_popularity(train: pd.DataFrame, outdir: Path = FIGURES_DIR) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(train["target"], bins=60, color="#55A868")
    ax.set_xlabel("log1p(total ratings)")
    ax.set_ylabel("Number of games")
    ax.set_title("Log-transformed popularity distribution (training set)")
    return _save(fig, "02_log_popularity_distribution.png", outdir)


def fig_price_vs_popularity(train: pd.DataFrame, outdir: Path = FIGURES_DIR) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(train["price"], train["target"], s=4, alpha=0.25, color="#4C72B0")
    ax.set_xlabel("Price (USD)")
    ax.set_ylabel("log1p(total ratings)")
    ax.set_title("Price vs. transformed popularity (training set)")
    return _save(fig, "03_price_vs_popularity.png", outdir)


def fig_age_vs_popularity(train: pd.DataFrame, outdir: Path = FIGURES_DIR) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(train["game_age"] / 365.25, train["target"], s=4, alpha=0.25,
               color="#C44E52")
    ax.set_xlabel("Game age (years, relative to May 2019)")
    ax.set_ylabel("log1p(total ratings)")
    ax.set_title("Game age vs. transformed popularity (training set)")
    return _save(fig, "04_age_vs_popularity.png", outdir)


def fig_genre_popularity(train: pd.DataFrame, outdir: Path = FIGURES_DIR,
                         top_n: int = 12) -> Path:
    # Long table: one row per (game, genre token)
    rows = []
    for _, r in train.iterrows():
        for g in str(r["genres"]).split(";"):
            g = g.strip()
            if g:
                rows.append((g, r["target"]))
    long = pd.DataFrame(rows, columns=["genre", "target"])
    top = long["genre"].value_counts().index[:top_n]
    long = long[long["genre"].isin(top)]
    fig, ax = plt.subplots(figsize=(8, 5))
    order = long.groupby("genre")["target"].median().sort_values().index
    sns.boxplot(data=long, x="genre", y="target", order=order, ax=ax,
                fliersize=1, palette="viridis")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_xlabel("Genre")
    ax.set_ylabel("log1p(total ratings)")
    ax.set_title(f"Popularity by top {top_n} genres (training set)")
    return _save(fig, "05_genre_popularity.png", outdir)


def fig_dev_publisher_frequency(train: pd.DataFrame, outdir: Path = FIGURES_DIR,
                                top_n: int = 15) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col, title in zip(axes, CATEGORICAL_FEATURES,
                              ["Developer frequency", "Publisher frequency"]):
        counts = train[col].value_counts().head(top_n)
        ax.barh(counts.index[::-1], counts.values[::-1], color="#8172B2")
        ax.set_xlabel("Number of games")
        ax.set_title(f"{title} (top {top_n}, training set)")
    return _save(fig, "06_dev_publisher_frequency.png", outdir)


def fig_correlation_heatmap(train: pd.DataFrame, outdir: Path = FIGURES_DIR) -> Path:
    cols = [c for c in NUMERIC_FEATURES if c in train.columns] + ["target"]
    corr = train[cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Correlation heatmap — numeric features & target (training set)")
    return _save(fig, "07_correlation_heatmap.png", outdir)


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
def make_all_figures(train: pd.DataFrame, outdir: Path = FIGURES_DIR) -> list[Path]:
    """Generate and save all EDA figures; return the list of saved paths."""
    paths = [
        fig_rating_distribution(train, outdir),
        fig_log_popularity(train, outdir),
        fig_price_vs_popularity(train, outdir),
        fig_age_vs_popularity(train, outdir),
        fig_genre_popularity(train, outdir),
        fig_dev_publisher_frequency(train, outdir),
        fig_correlation_heatmap(train, outdir),
    ]
    return paths
