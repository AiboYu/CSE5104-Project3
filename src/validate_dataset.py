"""Phase 1 — Dataset validation for Nik Davis's Steam Store Games dataset.

Reads the pristine data/raw/steam.csv and reports:
  - dimensions, column names, dtypes
  - missing values, duplicate rows, invalid values
  - zero-rating games (log1p target is 0)
  - categorical cardinalities
  - the five first raw rows
  - presence of all columns required by the proposal

Does NOT modify the raw file. Run from the project root:
    .venv/bin/python src/validate_dataset.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RAW_CSV = "data/raw/steam.csv"

# Columns required by the proposal (target components + input features)
TARGET_COLS = ["positive_ratings", "negative_ratings"]
INPUT_COLS = [
    "price",
    "release_date",
    "english",
    "developer",
    "publisher",
    "platforms",
    "required_age",
    "categories",
    "genres",
    "achievements",
]
EXCLUDED_COLS = [
    "positive_ratings",
    "negative_ratings",
    "owners",
    "average_playtime",
    "median_playtime",
    "appid",
    "name",
    "steamspy_tags",
]

IDENTIFIER_COLS = ["appid", "name"]  # retained only for error analysis


def _bar() -> None:
    print("=" * 78)


def main() -> None:
    _bar()
    print("DATASET VALIDATION — data/raw/steam.csv")
    _bar()

    df = pd.read_csv(RAW_CSV)
    n_rows, n_cols = df.shape
    print(f"Rows: {n_rows:,}   Columns: {n_cols}")
    print(f"Instances >= 500 (assignment minimum): {'YES' if n_rows >= 500 else 'NO'}")

    _bar()
    print("COLUMN NAMES (in file order)")
    for i, c in enumerate(df.columns, 1):
        print(f"  {i:>2}. {c}")

    _bar()
    print("DATA TYPES & NON-NULL COUNTS")
    print(df.dtypes.to_string())
    print("\nMemory usage:", df.memory_usage(deep=True).sum() / 1e6, "MB")

    _bar()
    print("MISSING VALUES (per column)")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("  None — every column is fully populated.")
    else:
        print(missing.to_string())

    _bar()
    print("DUPLICATE ROWS")
    n_dup_rows = int(df.duplicated().sum())
    print(f"  Fully duplicated rows: {n_dup_rows}")
    n_dup_appid = int(df["appid"].duplicated().sum())
    print(f"  Duplicated 'appid' values: {n_dup_appid}")

    _bar()
    print("TARGET CONSTRUCTION — log1p(positive_ratings + negative_ratings)")
    total = df["positive_ratings"] + df["negative_ratings"]
    print(f"  Total ratings: min={total.min()}, max={total.max()}, mean={total.mean():.1f}")
    zero = int((total == 0).sum())
    neg = int((total < 0).sum())
    print(f"  Zero-rating games (log1p target == 0): {zero:,} "
          f"({zero / n_rows:.2%} of rows)")
    print(f"  Negative total-ratings (invalid): {neg}")
    target = np.log1p(total)
    print(f"  log1p(target): min={target.min():.4f}, max={target.max():.4f}, "
          f"mean={target.mean():.4f}, NaN={int(target.isna().sum())}")

    _bar()
    print("INVALID / SUSPICIOUS VALUES")
    print(f"  negative price: {int((df['price'] < 0).sum())}")
    print(f"  negative required_age: {int((df['required_age'] < 0).sum())}")
    print(f"  negative positive_ratings: {int((df['positive_ratings'] < 0).sum())}")
    print(f"  negative negative_ratings: {int((df['negative_ratings'] < 0).sum())}")
    print(f"  negative average_playtime: {int((df['average_playtime'] < 0).sum())}")

    _bar()
    print("CATEGORICAL CARDINALITY (unique values)")
    for c in ["english", "developer", "publisher", "platforms", "required_age",
              "categories", "genres", "steamspy_tags", "owners"]:
        print(f"  {c:<18} : {df[c].nunique():,}")

    _bar()
    print("PROPOSAL COLUMN CHECK")
    all_required = TARGET_COLS + INPUT_COLS + EXCLUDED_COLS
    present = [c for c in all_required if c in df.columns]
    absent = [c for c in all_required if c not in df.columns]
    print(f"  Required columns present: {len(present)}/{len(all_required)}")
    if absent:
        print(f"  MISSING columns: {absent}")
    else:
        print("  All proposal-required columns exist. OK.")

    _bar()
    print("FIRST 5 RAW ROWS")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(df.head(5).to_string())

    _bar()
    print("VALIDATION COMPLETE")


if __name__ == "__main__":
    main()
