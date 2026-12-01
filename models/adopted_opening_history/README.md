# Adopted model: Pinnacle opening odds + historical correction

On 2026-11-30 the user chose **`history_linear_C0.03_alpha1`** for current project
use. This is the original **1,760 / 2,588 = 68.01%** 2023 candidate: C=.03,
alpha=1, threshold=.5, all original targets retained. Alpha=.95 ties its accuracy
in a later sensitivity scan; that variant is not substituted here.

This decision follows inspection of the reused 2023 development results. It is
not a claim of independent test performance or a retroactive pass of the
original training-period selection gate. On the same 2022 cohort, this candidate
scored 1,701/2,528 (67.29%), versus raw opening odds' 1,740 (68.83%). In 2023,
its log loss is .596723 versus raw opening odds' .591583. Final 2024–2025
evaluation has not been completed for this adopted market model. Main contains
separate historical-model evaluation artifacts; these are not this model's test results. The manifest preserves the earlier packaging-time access status. R4 remains the no-current-odds comparator/fallback.

Correction fitting uses **4,854 eligible matches in 2021–2022**, not the
starter history-only model's 16,186 training rows. Market forward comparisons
use 2021H2 and 2022. Earlier records supply historical features and reference
models. The 2023 cohort retains 101 rows without opening prices through exact
R4 fallback. See the [current setup](../../docs/modeling.md#current-adopted-setup--use-this-for-the-presentation)
for date semantics and the distinct source-population counts.

## Files and use

- `model.joblib`: the original fitted linear residual model, extracted without
  fitting from the existing R8 bundle. Only load trusted project model files.
- `manifest.json`: exact model identity, required input columns, training seasons,
  source/artifact hashes, environment and full-cohort replay verification.
- `validation_predictions.csv`: all 2,588 original development probabilities,
  outcomes and the same-cohort raw opening benchmark.

Use the existing feature preparation in
[`train_market_residual_round8.build_inputs`](../../scripts/train_market_residual_round8.py)
with `condition='opening'`. Historical features keep the established T−21 cutoff.
The required columns are listed in the manifest; `reference_probability` must
contain the correctly aligned R4 probabilities. These are prepared numeric
features, not a raw player-name table. Missing opening quotes return that R4
probability exactly.

From the repository root with `requirements-modeling.txt` installed:

```python
import joblib
import pandas as pd

model = joblib.load('models/adopted_opening_history/model.joblib')
x = pd.read_csv('prepared_opening_features.csv')
p_a = model.predict_proba(x, alpha=1.0)
predict_a = p_a >= 0.5
```

The replay uses the original development features from the
[downloadable experiment archive](../../docs/archive/README.md). After restoring
them, `python -m scripts.package_adopted_market` verifies the hashes, re-extracts
the original model, reloads it, and checks all 2023 probabilities to 1e-12 and
exact missing-price fallback. It performs zero fits and accesses no final-year
outcomes. The package is committed directly to Git; no API credential is needed
to load the model or inspect the saved predictions.

## Odds attribution

The adopted model uses [Pinnacle](https://www.pinnacle.com/en/) prices distributed
by [Valuebetennis](https://www.valuebetennis.com/en/donnees.htm), whose CSVs are
licensed CC BY 4.0. Opening/last-prematch labels follow the provider; the files
lack per-quote timestamps. See the source hashes in
[`data/market-manifest.json`](../../data/market-manifest.json).

Marathonbet via Tennis API was a separate negative comparison and is not an
input to this adopted model. The course notebook's
[Related Work](../../analysis.ipynb) documents both bookmakers and the distinct
data providers, alongside the scholarly comparisons.
