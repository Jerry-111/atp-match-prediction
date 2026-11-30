# Explicit surface in opening-price historical correction

Status: protocol fixed before the new fits, 2026-11-30. User requested adding
the current match's surface to the opening-price plus history candidate.

## Scope and evidence

Question: does explicitly conditioning the existing historical correction on
Hard / Clay / Grass improve predictions over its common-coefficient version?
The user supplies the idea and the Nadal/clay example. The assistant checks
implementation and runs one bounded comparison; this is not a resumed broad
search. Previously observed 2023 results include the 68.01% candidate. All new
results on that cohort are exploratory. 2024–2025 stays sealed.

Located code evidence: `candidate_specs` in
`scripts/train_market_residual_round8.py` keeps only `_diff` columns for the
linear candidate, excluding the raw `surface_is_clay`/`surface_is_grass`
indicators. Its 190 predictors already contain 62 surface-history differences.
Thus this is new explicit conditioning of existing information, not a newly
acquired external data source. No literature search or novelty claim is made.

## Fixed implementation

Keep the exact `history_linear_C0.03_alpha1` model specification, optimizer,
opening-logit offset, C=.03, alpha=1, clipping, training cutoff, 0.5 threshold
and exact R4 missing-quote fallback. Fit the original as a matched control.
Add precisely 380 interactions: each of the 190 original player differences
multiplied by the Clay indicator and by the Grass indicator. Hard is the
reference. This lets the correction coefficients differ by surface, with
regularization pulling deviations toward zero. Do not change original inputs.

A plain surface intercept would favor the arbitrarily assigned player A on a
given surface and violate P(A,B)+P(B,A)=1. Interactions preserve this symmetry.
No player-ID one-hot features, manual Nadal bonus, new sources, hyperparameter
search or follow-up fit based on the scores are part of this comparison.

Use the archived input matrix and target ordering, verified against archive
hashes. Refit both models for 2021H2, 2022 and 2023 (six fits total), using the
original market-date and T−21 eligibility masks. All targets remain, including
missing-odds rows. Save predictions, fit counts, model weights and checks.

## Evaluation, alternatives, and limitations

Primary comparison: number correct at the fixed threshold; secondary: mean
log loss and Brier score. Report pooled-cohort and per-surface results, and
paired corrected/newly-wrong counts. Descriptive improvement requires more
correct predictions without worse log loss in 2022 and 2023; otherwise retain
the existing candidates. This is not a fresh confirmatory upgrade gate.

Prediction: different surface-conditioned coefficients might improve accuracy
or probability loss. Counterpredictions: the market and existing surface
history already capture the signal; sparse grass history and the extra 380
coefficients may overfit. Changed regularization geometry is an alternative
explanation for any gain, so a gain cannot isolate a causal surface effect.
No independent human reviewer is present; automated invariance, reconstruction
and archived-control checks are technical checks, not independent peer review.

This adapts the scientific-brainstorming skill to one user-originated idea:
no artificial group voting, broad ideation, or simulated reviewer consensus.
The next action is the bounded pilot; no claim of validated SOTA is authorized
by the design. Record the outcome even if negative, with no adaptive search.
