# Interpretability

`NoriRegressor` subclasses scikit-learn's `RegressorMixin`/`BaseEstimator`, so it
works out of the box with [shapiq](https://github.com/mmschlk/shapiq) and the
sklearn interpretability ecosystem — no wrappers needed beyond the thin
convenience adapters in `synthefy_nori.interpretability`.

```bash
pip install "synthefy-nori[interpretability]"   # pulls in shapiq
```

Nori is **regression-only**, so all methods below operate on the regression
predictive mean.

## Shapley values & interactions (shapiq, recommended)

`get_nori_imputation_explainer` builds a `shapiq.TabularExplainer` that removes
features by **imputation** against a background set — the training context is
fixed across coalitions, so each coalition is a single `predict` call (cost set
by `budget`).

```python
from synthefy_nori import NoriRegressor
from synthefy_nori.interpretability.shapiq import get_nori_imputation_explainer

model = NoriRegressor(model="nori-1-5").fit(X_train, y_train)

# index="k-SII", max_order=2 captures pairwise interactions;
# use index="SV", max_order=1 for plain Shapley values.
explainer = get_nori_imputation_explainer(model, X_train, index="k-SII", max_order=2)
sv = explainer.explain(X_test[:1], budget=128)
print(sv)
sv.plot_waterfall()
```

`X_train` can be a DataFrame with text or categorical columns. The explainer
predicts through the fitted column names and imputes categorical features (the
non-numeric columns and the regressor's `categorical_columns`) by their most
common value; pass rows to `explain` as an object array in column order, such as
`X_test.iloc[[0]].to_numpy(dtype=object)`.

**Budget:** start at `128` and raise only if explanations look noisy. Guide:
`<10` features → 64–128; 10–20 → 128–512; 20+ → 512–2048.

> Note: TabPFN's fast Shapley path reuses a KV-cache across coalitions; Nori's
> public package does not ship that cache, so explanations run one forward per
> coalition — correct and budget-controlled, just not cache-accelerated.

## Partial dependence / ICE

```python
from synthefy_nori.interpretability.pdp import partial_dependence_plots
partial_dependence_plots(model, X_test, features=[0, 2], kind="average")  # "individual"/"both" for ICE
```

## Feature selection

```python
from synthefy_nori.interpretability.feature_selection import feature_selection
res = feature_selection(model, X_train, y_train, n_features_to_select=5, cv=3)
print(res.selected_indices, res.selected_score_mean)
```

Sequential selection re-fits in-context on every CV split, so keep it to a few
thousand samples and a modest feature count.

## Causal relations to the target (NoriCausal)

`NoriInterpreter(causal=True)` adds a causal view next to the permutation
importances: for every feature, the probability that it is a direct cause of the
target (P(feature → target)) and a direct effect of it (P(target → feature)),
from **NoriCausal**, a zero-shot model that reads the table once. An important
feature with a high `p_effect` and a low `p_cause` is more likely a proxy of the
target than a driver of it.

```python
from synthefy_nori.interpretability.glassbox import NoriInterpreter

interp = NoriInterpreter(causal=True).fit(X, y)   # the full table; regression targets only
interp.causal_ranking_       # per feature: p_cause, p_effect, target_coverage, importance
interp.causal_adjacency_     # (d+1, d+1) edge probabilities, [i, j] = P(i -> j); the target is last
interp.plot_causal_graph(out_path="causal.png")   # edges into / out of the target (target_only=False: all edges)
```

The weights download from `Synthefy/Nori-Causal` on first use
(`causal_checkpoint=` or `SYNTHEFY_NORICAUSAL_31M_CHECKPOINT` points at a local
file instead). The output is probabilities, not a decided graph: no cutoff is
applied. Up to 25 features the table is read in one pass; wider tables are read
as 30-column subsets with the target in every subset that contains it, until
each feature has been read with the target at least 3 times. The model is
trained on synthetic data and can be misled by hidden confounders and
near-duplicate columns, so treat the scores as evidence to check.

NoriCausal also works on its own, with or without a target:

```python
from synthefy_nori.causal import NoriCausal

causal = NoriCausal().fit(X, y)   # y is optional
causal.adjacency_                 # [i, j] = P(node i -> node j)
```

For whole-graph structure discovery without a target there is an opt-in model and mode. Nori-Causal v1.1
(`model="noricausal-31m-v1-1"`) is the same network trained further; with `mode="ensemble"` it runs ten
target-aware passes over the full table, each with a different random column in the target slot, and averages the
edge probabilities:

```python
causal = NoriCausal(model="noricausal-31m-v1-1", mode="ensemble", n_targets=10, threshold="calibrated").fit(X)
causal.graph_                     # 0/1 directed graph at the model's calibrated threshold
```

On wide tables (50+ columns) the full-table passes add spurious shortcut edges (`a -> c` when the truth is
`a -> b -> c`). `focused=True` re-scores such tables: every column also gets one target-aware pass over a
30-column table of itself and the 29 columns most strongly linked to it, so its likely causes, effects and
mediators are read together at a width the model was trained on. The focused and full-table probabilities are
averaged and decided at the model's calibrated focused threshold. The extra passes run batched, about 2-3x the
ensemble's time on a 50-100 column table; tables under 50 columns are unchanged:

```python
causal = NoriCausal(model="noricausal-31m-v1-1", mode="ensemble", focused=True, threshold="calibrated").fit(X)
causal.focused_                   # True when the table was re-scored
```

The defaults are unchanged: `NoriCausal()` and `NoriInterpreter(causal=True)` use the original `noricausal-31m`
model, which reads feature-target relations on small real tables better than v1.1 does.

Full runnable example: [`examples/interpretability_regression.py`](../examples/interpretability_regression.py).
