# CatBoost — Technical Explanation

Supporting material for the educational talk (Part D). All statements below are
accurate to what the experiment actually ran (`boosting_type="Plain"`, native
categorical handling for `developer`/`publisher`).

---

## 1. Gradient Boosted Decision Trees (GBDT)

GBDT builds an ensemble of **shallow decision trees one at a time**. Instead of
averaging independent trees (random forest), each new tree is trained to correct
the mistakes of the ones before it:

1. Start with a constant prediction (e.g., the mean target).
2. Compute the **residuals** — or more generally, the **negative gradient** of the
   loss w.r.t. the current predictions.
3. Fit a small tree to predict those residuals.
4. Add a scaled version of that tree to the ensemble (scaled by the learning rate).
5. Repeat steps 2–4 for a fixed number of iterations.

Final prediction = initial constant + Σ (learning_rate × tree_t).

## 2. Why sequential trees reduce error

Each tree targets what remains unexplained. Early trees capture the large,
systematic structure (e.g., "old AAA games are popular"); later trees chase
smaller and smaller corrections. Because each tree is weak (shallow), no single
tree can overfit much on its own, and the ensemble smooths their combined output.
This is why GBDT usually beats a single tree — it trades a small amount of
variance for a large reduction in bias.

## 3. CatBoost's native categorical handling

Classical GBDT requires categorical features to be numerically encoded first
(one-hot, label, or frequency encoding — exactly what our baselines did).
CatBoost handles categoricals **natively**: each category is replaced by a
**target statistic (CTR)** — e.g., the average target over all rows sharing that
category — optionally combined with the overall mean.

**The leakage problem.** If the target statistic for row *i* includes row *i*'s own
target, the feature leaks the label and the model can overfit / be over-optimistic.
CatBoost avoids this by computing the statistic for row *i* using only the rows
that come *before* it in a random permutation — never row *i* itself.

## 4. Ordered Target Statistics

"Ordered target statistics" is the formal name for that permutation-based fix:
assign every training row a position in a random order, and estimate a category's
target statistic from the *previous* rows only. This prevents the category's
encoded value from containing the row's own target, which would otherwise be
target leakage. It is the default behaviour for CatBoost's categorical features.

## 5. Ordered Boosting (distinct from Ordered Target Statistics)

Ordered Boosting is a *separate* technique, orthogonal to categorical encoding.
It addresses a different leakage: the fact that in gradient boosting, the
gradient for row *i* is computed using a model that has already seen row *i*,
which can bias the model toward the training data (a form of overfitting).

Ordered Boosting trains the tree for row *i* using a "support" model that was
fitted *without* row *i*, so the gradients are less optimistic. This is enabled
by `boosting_type="Ordered"`.

**Key distinction:**
- **Ordered Target Statistics** → fixes leakage in *categorical feature encoding*.
- **Ordered Boosting** → fixes leakage in *gradient/error computation*.

## 6. CatBoost vs a single Decision Tree

| Aspect | Single Decision Tree | CatBoost |
|--------|----------------------|----------|
| Model | one (possibly deep) tree | ensemble of many shallow trees |
| Categoricals | must pre-encode | native target statistics |
| Capacity | fixed by tree depth | grows with iterations, regularized |
| Generalization | prone to overfit when deep | strong via boosting + regularization |
| Training cost | very low | higher (sequential trees) |

Our own results illustrate the single-tree weakness: the Decision Tree's train
RMSE collapsed to ~0.05 at unbounded depth while validation RMSE rose to ~1.87.

## 7. Strengths, weaknesses, trade-offs

**Strengths.** State-of-the-art accuracy on tabular data; native, leak-resistant
categorical handling (ideal for our 17k developers / 14k publishers); robust to
unscaled features; symmetric ("oblivious") trees by default give fast inference
and natural regularization; built-in feature-importance.

**Weaknesses / trade-offs.** Slower to train than a single tree or linear model
(sequential dependency between trees); more memory; can still overfit if run for
too many iterations without validation; a "black box" relative to a single
interpretable tree (though feature importance helps).

## 8. What this experiment actually used

- `boosting_type="Plain"` — standard gradient boosting. **Ordered Boosting was
  NOT enabled.**
- `loss_function="RMSE"`, `random_seed=42`, `thread_count=1`.
- Fixed iteration counts (no early stopping) for reproducible cross-validation.
- Native categorical handling (target statistics) for `developer`/`publisher`,
  passed via `cat_features` — same underlying multi-hot/numeric features as the
  baselines, no numerical scaling.
