# Predicting Steam Game Popularity with CatBoost

**CSE5104 — Data Mining, Project 3 (Fall 2026)**
**Group:** Aibo Yu & Nina Chen

A reproducible study of whether **CatBoost regression** — a gradient-boosted tree
model with native categorical handling — predicts Steam game popularity more
accurately than three course-taught baselines (Linear Regression, k-NN Regression,
Decision Tree Regression).

---

## 1. Research motivation

As people interested in game development, we want to understand which observable
game characteristics (price, age, developer, publisher, genre, platform) relate to
historical popularity. We model popularity as the **log-transformed total number of
user ratings**, a proxy for how many people engaged with a game up to the data's
collection date.

## 2. Dataset

- **Source:** Nik Davis, *Steam Store Games* — collected from the Steam Store and
  SteamSpy APIs (May 2019).
- **URL:** https://www.kaggle.com/datasets/nikdavis/steam-store-games
- **License:** CC BY 4.0 (attribution required; redistribution permitted).
- **Size:** 27,075 games × 18 columns (`data/raw/steam.csv`, ~5.8 MB, **included**).

## 3. Prediction target

```python
target = np.log1p(positive_ratings + negative_ratings)
```

`positive_ratings + negative_ratings` is the total review count, a proxy for
*historical* popularity (not future sales). The log transform tames a heavy right
tail (1 → ~3.05M ratings).

## 4. Features & excluded columns

**Input features** — `price`, `game_age` (release date vs. the May 2019 snapshot),
`english`, `developer`, `publisher`, `platforms` (multi-hot), `required_age`,
`categories` (multi-hot), `genres` (multi-hot), `achievements`.

**Excluded from model inputs** — `positive_ratings`, `negative_ratings` (target),
`owners`, `average_playtime`, `median_playtime` (popularity leakage), `appid`,
`name` (identifiers, kept only for error analysis), `steamspy_tags` (per plan).

## 5. Experimental methodology

- **Split:** fixed 80/20 train/test (`random_state=42`) → 21,660 train / 5,415 test.
  The test set was held out and never used for training, preprocessing fitting,
  hyperparameter selection, or model comparison until final evaluation.
- **Cross-validation:** 5-fold CV on the training partition (`shuffle=True`,
  `random_state=42`), identical folds across all models.
- **Preprocessing:** two pipelines. *Baseline* — `StandardScaler` on numeric +
  frequency-encoded `developer`/`publisher`, multi-hot vocabularies. *CatBoost* —
  `developer`/`publisher` preserved as native categorical strings (no scaling).
  Every learned transformation is fit **inside each CV training fold** (no leakage).
- **Metrics:** RMSE (primary) and MAE (secondary) on the transformed target.

## 6. Models & selected hyperparameters (frozen)

| Model | Final hyperparameters |
|-------|-----------------------|
| Linear Regression | ordinary least squares |
| k-NN Regression | `n_neighbors=15`, `weights="distance"`, `metric="manhattan"`, `n_jobs=1` |
| Decision Tree | `max_depth=10`, `min_samples_split=50`, `min_samples_leaf=5`, `random_state=42` |
| CatBoost | `depth=8`, `iterations=600`, `learning_rate=0.1`, `l2_leaf_reg=3.0`, `boosting_type="Plain"`, `random_seed=42`, `thread_count=1`, `loss_function="RMSE"` |

Hyperparameters were selected by 5-fold cross-validation on the training data and
frozen before the hold-out test set was accessed.

## 7. Final results (hold-out test set, 5,415 samples)

| Model | CV RMSE | Test RMSE | Test MAE |
|-------|---------|-----------|----------|
| Linear Regression | 1.4498 | 1.5279 | 1.1440 |
| k-NN Regression | 1.4171 | 1.4316 | 1.0709 |
| Decision Tree | 1.4417 | 1.4604 | 1.1056 |
| **CatBoost** | **1.2283** | **1.2299** | **0.9366** |

CatBoost improves test RMSE by **+19.5 %** (vs. Linear), **+15.8 %** (vs. Decision
Tree), and **+14.1 %** (vs. the strongest baseline, k-NN).

## 8. Runtime methodology

- `time.perf_counter()`; search / preprocess / fit / test-transform / test-predict
  are measured separately. Prediction time is on the same 5,415 test samples for all
  models. Median of 3 repetitions. Hardware: **Apple M2 Pro (10-core), arm64,
  macOS, Python 3.13**.
- Threads pinned to 1: `pin_threads()` sets `OMP/OPENBLAS/MKL/VECLIB/NUMEXPR=1`;
  CatBoost `thread_count=1`; kNN `n_jobs=1`.

| Model | Fit (s) | Test predict (s) |
|-------|---------|------------------|
| Linear | 0.020 | 0.0008 |
| k-NN | 0.002 | 3.09 |
| Decision Tree | 0.057 | 0.0011 |
| CatBoost | 16.80 | 0.0048 |

## 9. Key findings

- CatBoost is the most accurate model on both CV and the hold-out test set, with
  nearly identical CV and test RMSE (stable generalization).
- Error is concentrated on **unusually popular games** (top 5 % have ~2.2× higher
  MAE) and **rare developers/publishers**.
- `game_age`, `price`, and `publisher` are the most influential features (CatBoost
  feature importance).
- On a few viral titles (Doki Doki Literature Club!, Undertale, Beat Saber), k-NN
  genuinely beat CatBoost — a concrete failure mode.

## 10. Limitations

- Feature importance reflects model usage, **not causation**.
- Total ratings measure *past* accumulated popularity, not future sales.
- The May 2019 snapshot excludes post-2019 games.
- Unobserved factors (streamer influence, word-of-mouth, cultural events) are
  *possible* explanations for large errors on viral games — not experimentally
  established causes.
- CatBoost is recommended for this benchmark task, not as a production-validated
  system. Its improvement is consistent with native categorical handling and
  boosting, but no controlled ablation isolated a single cause.

## 11. Repository structure

```
.
├── src/                    # reusable modules
│   ├── preprocess.py        #   cleaning, target, split, CV, pipelines
│   ├── eda.py               #   exploratory-analysis figures
│   ├── baselines.py         #   Linear / kNN / Decision Tree + tuning
│   ├── catboost_model.py    #   CatBoost + tuning + learning curve
│   ├── model_configs.py     #   frozen final hyperparameters
│   ├── final_evaluation.py  #   hold-out evaluation + timing
│   ├── error_analysis.py    #   good/bad cases, subgroups, importance
│   └── evaluation.py        #   metrics, timing, plotting
├── notebooks/              # 01_preprocessing · 02_baseline · 03_catboost · 04_error_analysis
├── scripts/                # run_baselines · run_catboost · run_final_evaluation ·
│                           # verify_reproducibility · demo_lightweight · build_experiment_card
├── tests/                  # 48 tests
├── results/figures/        # 21 figures
├── results/tables/         # machine-readable results (CSV/JSON)
├── results/experiment_card.pdf  # Part C one-page card
├── data/raw/steam.csv      # dataset (CC BY 4.0)
├── data/processed/         # split_indices.json + cv_folds.json
└── docs/catboost_explanation.md
```

## 12. Installation & setup

```bash
git clone <repo-url> && cd steam-popularity-project3
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Dataset:** `data/raw/steam.csv` is included (CC BY 4.0). To re-download it (requires a
Kaggle API token):

```bash
kaggle datasets download -d nikdavis/steam-store-games -p data/raw/
cd data/raw && unzip -o steam-store-games.zip && cd ../..
```

Verify the raw file (optional):
`shasum -a 256 data/raw/steam.csv` → `783087562c9bab27faf7c4c1c8040269489ab2fc2054549971be01eb6c007f99`.

## 13. Execution paths

**A. Full reproduction** (includes hyperparameter searches; ~15 min):

```bash
.venv/bin/python src/validate_dataset.py            # dataset sanity checks
.venv/bin/python scripts/run_baselines.py           # baselines + CV tuning
.venv/bin/python scripts/run_catboost.py            # CatBoost + 4-model comparison
.venv/bin/python scripts/run_final_evaluation.py    # hold-out eval + analysis
.venv/bin/python scripts/verify_reproducibility.py  # integrity check
```

**B. Lightweight demonstration** (frozen configs + saved outputs; ~20 s):

```bash
.venv/bin/python scripts/demo_lightweight.py
# or the equivalent notebook:
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/04_error_analysis.ipynb
```

Path B trains CatBoost live with the frozen parameters and loads the pre-computed
four-model benchmark and good/bad cases; it does **not** re-run any grid search.

**Part C (Experiment Card):**

```bash
.venv/bin/python scripts/build_experiment_card.py   # -> results/experiment_card.pdf (+ PNG preview)
```

## 14. Notebook guide

| Notebook | Searchable section |
|----------|--------------------|
| `01_preprocessing.ipynb` | **Data preprocessing** — cleaning, target, feature engineering, fixed split |
| `02_baseline_evaluation.ipynb` | **Baseline evaluation** — Linear/kNN/Tree CV + tuning |
| `03_catboost.ipynb` | **Novel technique fitting** — CatBoost native categoricals + tuning |
| `04_error_analysis.ipynb` | **Error / failure-mode inspection** — good/bad cases, subgroups, importance |

## 15. Testing

```bash
.venv/bin/python -m pytest tests/ -q   # 48 passed
```

## 16. GenAI usage disclosure

ChatGPT and Claude Code (DeepSeek) were used to assist with project planning,
coding, documentation, and analysis.
