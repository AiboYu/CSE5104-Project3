"""Tests for Phase 2 preprocessing: cleaning, target, split, CV, pipelines.

Covers the verification requirements:
  - raw file unchanged
  - fixed 80/20 split with no train/test overlap
  - CV folds stay inside the training partition
  - prohibited columns never enter model features
  - missing/unseen categories handled correctly
  - frequency encoding and multi-hot vocab fit on train only (no leakage)
  - no NaN/inf after preprocessing
  - deterministic output
"""

from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd
import pytest

from src.preprocess import (
    CATEGORICAL_FEATURES,
    MULTILABEL_FEATURES,
    NUMERIC_FEATURES,
    PROHIBITED_FEATURES,
    RAW_CSV,
    FrequencyEncoder,
    MultiLabelMultiHotEncoder,
    SteamPreprocessor,
    build_target,
    clean_data,
    fixed_split,
    load_raw_data,
    make_cv_splits,
    validation_report,
)

RAW_SHA256 = "783087562c9bab27faf7c4c1c8040269489ab2fc2054549971be01eb6c007f99"


def _token_count(frame: pd.DataFrame, col: str) -> int:
    """Independent count of unique individual tokens in a multi-label column."""
    tokens = set()
    for v in frame[col].astype(str):
        for t in v.split(";"):
            t = t.strip()
            if t:
                tokens.add(t)
    return len(tokens)


def _fit_transform(kind, train, apply_df):
    prep = SteamPreprocessor(kind=kind).fit(train)
    return (
        prep.transform(train),
        prep.transform(apply_df),
        prep.get_feature_names_out(),
        prep.categorical_features,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return load_raw_data()


@pytest.fixture(scope="module")
def cleaned(raw: pd.DataFrame) -> pd.DataFrame:
    return clean_data(raw)


@pytest.fixture(scope="module")
def split(cleaned: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return fixed_split(cleaned, save=False)


# ---------------------------------------------------------------------------
# 1. Raw data integrity
# ---------------------------------------------------------------------------
def test_raw_file_unchanged():
    digest = hashlib.sha256(RAW_CSV.read_bytes()).hexdigest()
    assert digest == RAW_SHA256


def test_raw_shape(raw):
    assert raw.shape == (27075, 18)


# ---------------------------------------------------------------------------
# 2. Cleaning
# ---------------------------------------------------------------------------
def test_no_rows_dropped(cleaned):
    assert len(cleaned) == 27075


def test_missing_categoricals_imputed(cleaned):
    assert cleaned["developer"].isna().sum() == 0
    assert cleaned["publisher"].isna().sum() == 0
    assert "Unknown" in set(cleaned["developer"])
    assert "Unknown" in set(cleaned["publisher"])


def test_game_age_nonnegative(cleaned):
    assert (cleaned["game_age"] >= 0).all()
    assert cleaned["game_age"].isna().sum() == 0


def test_target_definition(cleaned):
    expected = np.log1p(cleaned["positive_ratings"] + cleaned["negative_ratings"])
    assert np.allclose(cleaned["target"], expected)
    assert cleaned["target"].isna().sum() == 0
    assert np.isinf(cleaned["target"]).sum() == 0


def test_validation_report_clean(cleaned):
    rep = validation_report(cleaned)
    assert rep["n_rows"] == 27075
    assert rep["missing_developer"] == 0
    assert rep["missing_publisher"] == 0
    assert rep["future_release_dates"] == 0
    assert rep["negative_price"] == 0
    assert rep["nan_target"] == 0
    assert rep["inf_target"] == 0


# ---------------------------------------------------------------------------
# 3. Split + cross-validation
# ---------------------------------------------------------------------------
def test_split_sizes(split):
    train_idx, test_idx = split
    assert len(train_idx) == 21660
    assert len(test_idx) == 5415


def test_split_no_overlap_and_complete(split):
    train_idx, test_idx = split
    assert len(np.intersect1d(train_idx, test_idx)) == 0
    assert len(np.union1d(train_idx, test_idx)) == 27075


def test_cv_folds_train_partition_only(split):
    train_idx, _test_idx = split
    folds = make_cv_splits(train_idx, save=False)
    assert len(folds) == 5
    test_set = set(_test_idx.tolist())
    seen_val = set()
    for f in folds:
        tr = np.array(f["train_index"])
        va = np.array(f["val_index"])
        assert set(va.tolist()).issubset(set(train_idx.tolist()))
        assert set(va.tolist()).isdisjoint(test_set)
        assert len(np.intersect1d(tr, va)) == 0
        assert len(np.union1d(tr, va)) == len(train_idx)
        seen_val.update(va.tolist())
    assert seen_val == set(train_idx.tolist())


# ---------------------------------------------------------------------------
# 4. Prohibited columns / feature sets
# ---------------------------------------------------------------------------
def test_prohibited_columns_never_in_features(cleaned, split):
    train_idx, test_idx = split
    train = cleaned.iloc[train_idx]
    test = cleaned.iloc[test_idx]
    for kind in ("baseline", "catboost"):
        X_train, X_test, names, _ = _fit_transform(kind, train, test)
        assert set(names).isdisjoint(set(PROHIBITED_FEATURES))
        assert set(X_train.columns).isdisjoint(set(PROHIBITED_FEATURES))
        assert set(X_test.columns).isdisjoint(set(PROHIBITED_FEATURES))


def test_feature_counts(cleaned, split):
    train_idx, test_idx = split
    train = cleaned.iloc[train_idx]
    test = cleaned.iloc[test_idx]

    mh_expected = sum(_token_count(train, c) for c in MULTILABEL_FEATURES)
    total = len(NUMERIC_FEATURES) + mh_expected + len(CATEGORICAL_FEATURES)

    Xb, _, names_b, cat_b = _fit_transform("baseline", train, test)
    assert len(names_b) == total
    assert cat_b == []
    assert Xb.shape[1] == total

    Xc, _, names_c, cat_c = _fit_transform("catboost", train, test)
    assert len(names_c) == total
    assert cat_c == ["developer", "publisher"]
    assert names_c == names_b  # same underlying feature set


def test_multihot_width_matches_train_vocab(cleaned, split):
    train_idx, _ = split
    train = cleaned.iloc[train_idx]
    mh = MultiLabelMultiHotEncoder(MULTILABEL_FEATURES).fit(train)
    names = mh.get_feature_names_out()
    for c in MULTILABEL_FEATURES:
        actual = sum(1 for n in names if n.startswith(c + "__"))
        assert actual == _token_count(train, c)


# ---------------------------------------------------------------------------
# 5. Leakage: encoders learn only from training rows
# ---------------------------------------------------------------------------
def test_frequency_encoder_unseen_maps_to_zero():
    enc = FrequencyEncoder(["dev"]).fit(pd.DataFrame({"dev": ["A", "A", "B"]}))
    out = enc.transform(pd.DataFrame({"dev": ["A", "B", "C"]}))
    assert out["dev"].tolist() == [2, 1, 0]  # C unseen -> 0


def test_multihot_vocab_fit_on_train_only():
    train = pd.DataFrame({"g": ["a;b", "b", "c"]})
    mh = MultiLabelMultiHotEncoder(["g"]).fit(train)
    apply = mh.transform(pd.DataFrame({"g": ["a", "d;b", "a;b;c"]}))
    assert "g__d" not in apply.columns  # 'd' only in apply -> no column
    assert apply.loc[1, "g__b"] == 1
    assert apply.loc[2, "g__c"] == 1


def test_frequency_counts_reflect_train_only(cleaned, split):
    train_idx, _ = split
    train = cleaned.iloc[train_idx]
    enc = FrequencyEncoder(CATEGORICAL_FEATURES).fit(train)
    dev = train["developer"].value_counts().idxmax()
    enc_train = enc.transform(train)
    row = train[train["developer"] == dev].index[0]
    assert enc_train.loc[row, "developer"] == int(train["developer"].value_counts()[dev])


# ---------------------------------------------------------------------------
# 6. No NaN/inf + determinism
# ---------------------------------------------------------------------------
def test_no_nan_inf_after_preprocess(cleaned, split):
    train_idx, test_idx = split
    train = cleaned.iloc[train_idx]
    test = cleaned.iloc[test_idx]
    for kind in ("baseline", "catboost"):
        X_train, X_test, _, _ = _fit_transform(kind, train, test)
        assert not X_train.isna().any().any()
        assert not X_test.isna().any().any()
        assert not np.isinf(X_train.select_dtypes(include="number")).any().any()
        assert not np.isinf(X_test.select_dtypes(include="number")).any().any()


def test_deterministic(cleaned, split):
    train_idx, test_idx = split
    train = cleaned.iloc[train_idx]
    test = cleaned.iloc[test_idx]
    for kind in ("baseline", "catboost"):
        a = SteamPreprocessor(kind=kind).fit(train).transform(test)
        b = SteamPreprocessor(kind=kind).fit(train).transform(test)
        pd.testing.assert_frame_equal(a, b)


def test_catboost_preserves_native_categorical(cleaned, split):
    train_idx, _ = split
    train = cleaned.iloc[train_idx]
    prep = SteamPreprocessor(kind="catboost").fit(train)
    X = prep.transform(train)
    for c in CATEGORICAL_FEATURES:
        assert pd.api.types.is_string_dtype(X[c].dtype)
        assert X[c].apply(lambda v: isinstance(v, str)).all()


def test_baseline_scales_numeric(cleaned, split):
    train_idx, _ = split
    train = cleaned.iloc[train_idx]
    prep = SteamPreprocessor(kind="baseline").fit(train)
    X = prep.transform(train)
    assert np.allclose(X["price"].mean(), 0.0, atol=1e-9)
    assert np.allclose(X["price"].std(ddof=0), 1.0, atol=1e-9)
