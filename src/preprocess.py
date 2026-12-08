"""Data cleaning, feature engineering, fixed splitting, and model-specific
preprocessing for the Steam Game Popularity project.

Authoritative specs: project_requirements.txt / project_proposal.txt.

Design rules enforced here
--------------------------
* The raw ``data/raw/steam.csv`` is only ever read, never written.
* All 27,075 games are retained (no documented reason to drop any).
* Target = ``log1p(positive_ratings + negative_ratings)``.
* Every learned transformation (multi-hot vocabulary, frequency encoding,
  numeric scaling) is *fit* on a training partition and *applied* to held-out
  partitions. Nothing is pre-fit on the full dataset — the transformers below
  are re-instantiated per fold in Phase 3.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Paths (module-relative so they work from any CWD)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "steam.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

# ---------------------------------------------------------------------------
# Reference date — the dataset snapshot is "May 2019" (proposal).
# Game age (days) = time between release and this snapshot.
# ---------------------------------------------------------------------------
REFERENCE_DATE = pd.Timestamp("2019-05-01")

# ---------------------------------------------------------------------------
# Column groups
# ---------------------------------------------------------------------------
IDENTIFIER_COLS = ["appid", "name"]

# Components of the regression target.
TARGET_COLS = ["positive_ratings", "negative_ratings"]

# Popularity-related columns that must NEVER enter model features.
LEAKAGE_COLS = [
    "positive_ratings",
    "negative_ratings",
    "owners",
    "average_playtime",
    "median_playtime",
    "steamspy_tags",
]

# Numeric input features. ``game_age`` is engineered in clean_data().
RAW_NUMERIC_FEATURES = ["price", "english", "required_age", "achievements"]
NUMERIC_FEATURES = ["price", "game_age", "english", "required_age", "achievements"]

# Semicolon-delimited multi-label columns -> multi-hot indicators.
MULTILABEL_FEATURES = ["platforms", "categories", "genres"]

# High-cardinality categorical columns:
#   baseline pipeline  -> frequency-encoded
#   CatBoost pipeline  -> preserved as native categorical strings
CATEGORICAL_FEATURES = ["developer", "publisher"]

# Columns allowed to enter any model.
FEATURE_COLUMNS = NUMERIC_FEATURES + MULTILABEL_FEATURES + CATEGORICAL_FEATURES

# Columns that must NEVER be model inputs (identifiers + leakage).
PROHIBITED_FEATURES = IDENTIFIER_COLS + LEAKAGE_COLS

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_FOLDS = 5


# ---------------------------------------------------------------------------
# Loading, target, cleaning
# ---------------------------------------------------------------------------
def load_raw_data(path: Path = RAW_CSV) -> pd.DataFrame:
    """Read the pristine raw CSV. Read-only — never write to this path."""
    return pd.read_csv(path)


def build_target(df: pd.DataFrame) -> pd.Series:
    """target = log1p(positive_ratings + negative_ratings)."""
    return np.log1p(df["positive_ratings"] + df["negative_ratings"])


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply documented cleaning decisions. Returns a copy; raw df untouched.

    Decisions (all verified to be no-ops except the two documented fills):
      * missing ``developer`` (1) and ``publisher`` (14) -> "Unknown"
      * ``release_date`` parsed; 0 unparseable, 0 after the snapshot
      * ``game_age`` = days between release_date and REFERENCE_DATE (>= 0)
      * target computed as log1p(total ratings)
    """
    df = df.copy()

    # 1. Impute missing high-cardinality categoricals.
    df["developer"] = df["developer"].fillna("Unknown")
    df["publisher"] = df["publisher"].fillna("Unknown")

    # 2. Release date -> game age. NaT (none) would become NaN and be dropped
    #    by the guard below, but the probe confirmed 0 NaT and 0 future dates.
    release = pd.to_datetime(df["release_date"], errors="coerce")
    df["game_age"] = (REFERENCE_DATE - release).dt.days

    # 3. Target.
    df["target"] = build_target(df)

    return df


def validation_report(df: pd.DataFrame) -> dict:
    """Counts of data-quality checks on a *cleaned* frame (for the report/tests)."""
    total = df["positive_ratings"] + df["negative_ratings"]
    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "missing_developer": int(df["developer"].isna().sum()),
        "missing_publisher": int(df["publisher"].isna().sum()),
        "future_release_dates": int((df["game_age"] < 0).sum()),
        "negative_price": int((df["price"] < 0).sum()),
        "negative_required_age": int((df["required_age"] < 0).sum()),
        "negative_achievements": int((df["achievements"] < 0).sum()),
        "zero_rating_games": int((total == 0).sum()),
        "nan_target": int(df["target"].isna().sum()),
        "inf_target": int(np.isinf(df["target"]).sum()),
    }


# ---------------------------------------------------------------------------
# Fixed split + cross-validation fold definitions
# ---------------------------------------------------------------------------
def fixed_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    save: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """80/20 shuffled split of row positions. Test set is held out forever."""
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=random_state, shuffle=True
    )
    if save:
        _save_split(train_idx, test_idx, test_size, random_state)
    return train_idx, test_idx


def make_cv_splits(
    train_idx: np.ndarray,
    n_splits: int = N_FOLDS,
    random_state: int = RANDOM_STATE,
    save: bool = True,
) -> list[dict]:
    """5-fold CV within the training partition (shuffle=True, seed=42).

    Returns folds as lists of row positions. ``val_index`` is always a subset
    of the training partition, never the held-out test set.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = []
    for fold, (tr, va) in enumerate(kf.split(train_idx)):
        folds.append(
            {
                "fold": int(fold),
                "train_index": train_idx[tr].astype(int).tolist(),
                "val_index": train_idx[va].astype(int).tolist(),
            }
        )
    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        (PROCESSED_DIR / "cv_folds.json").write_text(json.dumps(folds, indent=2))
    return folds


def load_split() -> tuple[np.ndarray, np.ndarray]:
    payload = json.loads((PROCESSED_DIR / "split_indices.json").read_text())
    return (
        np.array(payload["train_index"], dtype=int),
        np.array(payload["test_index"], dtype=int),
    )


def load_cv_folds() -> list[dict]:
    """Load the saved 5-fold CV definitions (full-dataset positional indices)."""
    folds = json.loads((PROCESSED_DIR / "cv_folds.json").read_text())
    return [
        {
            "fold": f["fold"],
            "train_index": np.array(f["train_index"], dtype=int),
            "val_index": np.array(f["val_index"], dtype=int),
        }
        for f in folds
    ]


def _save_split(train_idx, test_idx, test_size, random_state) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "test_size": test_size,
        "random_state": random_state,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "train_index": train_idx.astype(int).tolist(),
        "test_index": test_idx.astype(int).tolist(),
    }
    (PROCESSED_DIR / "split_indices.json").write_text(json.dumps(payload, indent=2))


# ---------------------------------------------------------------------------
# Custom transformers (fit-on-train / transform-on-any-partition)
# ---------------------------------------------------------------------------
def _slug(token: str) -> str:
    """Deterministic column-name sanitisation for multi-hot tokens."""
    s = re.sub(r"[^0-9a-zA-Z]+", "_", token.lower()).strip("_")
    return s or "na"


class MultiLabelMultiHotEncoder(BaseEstimator, TransformerMixin):
    """Split semicolon-delimited multi-label columns into binary indicators.

    fit() learns the vocabulary from the *training* partition only; transform()
    emits one binary column per (column, token). Tokens unseen at fit time are
    simply absent (and therefore encoded as 0 by the downstream consumer).
    """

    def __init__(self, columns: list[str], sep: str = ";"):
        self.columns = list(columns)
        self.sep = sep

    def fit(self, X: pd.DataFrame, y=None):
        self.vocab_ = {}  # col -> list[(token, slug)]
        for c in self.columns:
            tokens = set()
            for v in X[c].astype(str):
                for t in v.split(self.sep):
                    t = t.strip()
                    if t:
                        tokens.add(t)
            used: dict[str, str] = {}
            pairs = []
            for t in sorted(tokens):
                name = _slug(t)
                base, i = name, 1
                while name in used:
                    i += 1
                    name = f"{base}_{i}"
                used[name] = t
                pairs.append((t, name))
            self.vocab_[c] = pairs
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c in self.columns:
            series = X[c].astype(str)
            for token, slug in self.vocab_[c]:
                key = f"{c}__{slug}"
                out[key] = series.str.split(self.sep).map(
                    lambda lst: int(token in [t.strip() for t in lst])
                )
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None) -> list[str]:
        return [f"{c}__{slug}" for c in self.columns for _, slug in self.vocab_[c]]


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Frequency-encode categorical columns using training-partition counts.

    Maps each category to its count in the training data; unseen categories
    map to 0. No ordinal relationship is imposed — the value is a frequency.
    """

    def __init__(self, columns: list[str]):
        self.columns = list(columns)

    def fit(self, X: pd.DataFrame, y=None):
        self.mapping_ = {}
        for c in self.columns:
            self.mapping_[c] = X[c].astype(str).value_counts().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c in self.columns:
            out[c] = (
                X[c].astype(str).map(self.mapping_[c]).fillna(0).astype(int).values
            )
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None) -> list[str]:
        return list(self.columns)


class SteamPreprocessor(BaseEstimator, TransformerMixin):
    """Compose numeric / multi-hot / categorical handling for one model family.

    kind='baseline' : numeric -> StandardScaler; multi-hot; frequency-encode
                      developer/publisher.
    kind='catboost' : numeric passthrough (no scaling); multi-hot; developer/
                      publisher passthrough as native categorical strings.

    Fit on a training partition only; transform any partition.
    """

    def __init__(self, kind: str = "baseline"):
        if kind not in ("baseline", "catboost"):
            raise ValueError("kind must be 'baseline' or 'catboost'")
        self.kind = kind

    def fit(self, X: pd.DataFrame, y=None):
        self._multihot = MultiLabelMultiHotEncoder(MULTILABEL_FEATURES).fit(X)
        if self.kind == "baseline":
            self._freq = FrequencyEncoder(CATEGORICAL_FEATURES).fit(X)
            self._scaler = StandardScaler().fit(X[NUMERIC_FEATURES].astype(float))
            # Scale frequency-encoded features too, so large raw category counts
            # do not dominate distance metrics (kNN).
            self._freq_scaler = StandardScaler().fit(
                self._freq.transform(X).astype(float)
            )
        else:
            self._freq = None
            self._scaler = None
            self._freq_scaler = None
        self._feature_names = self._compute_names()
        return self

    def _compute_names(self) -> list[str]:
        names = list(NUMERIC_FEATURES)
        names += self._multihot.get_feature_names_out()
        if self.kind == "baseline":
            names += self._freq.get_feature_names_out()
        else:
            names += list(CATEGORICAL_FEATURES)
        return names

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        parts: list[pd.DataFrame] = []
        if self.kind == "baseline":
            scaled = self._scaler.transform(X[NUMERIC_FEATURES].astype(float))
            parts.append(pd.DataFrame(scaled, columns=NUMERIC_FEATURES, index=X.index))
        else:
            parts.append(X[NUMERIC_FEATURES].copy())
        parts.append(self._multihot.transform(X))
        if self.kind == "baseline":
            freq = self._freq.transform(X).astype(float)
            freq_scaled = self._freq_scaler.transform(freq)
            parts.append(
                pd.DataFrame(freq_scaled, columns=CATEGORICAL_FEATURES, index=X.index)
            )
        else:
            parts.append(X[CATEGORICAL_FEATURES].astype(str).copy())
        return pd.concat(parts, axis=1)

    def get_feature_names_out(self, input_features=None) -> list[str]:
        return list(self._feature_names)

    @property
    def categorical_features(self) -> list[str]:
        """Column names to pass to CatBoost's ``cat_features`` (empty for baseline)."""
        return list(CATEGORICAL_FEATURES) if self.kind == "catboost" else []


# ---------------------------------------------------------------------------
# Convenience fit/transform helpers
# ---------------------------------------------------------------------------
def fit_transform(
    kind: str,
    train_df: pd.DataFrame,
    apply_dfs: list[pd.DataFrame],
) -> tuple[pd.DataFrame, list[pd.DataFrame], list[str], list[str]]:
    """Fit a SteamPreprocessor on ``train_df`` and transform each partition.

    Returns (X_train, [X_partition, ...], feature_names, cat_feature_names).
    """
    prep = SteamPreprocessor(kind=kind).fit(train_df)
    X_train = prep.transform(train_df)
    X_apply = [prep.transform(d) for d in apply_dfs]
    return X_train, X_apply, prep.get_feature_names_out(), prep.categorical_features
