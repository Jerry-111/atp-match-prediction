# Round 14: historical final-recorded serve directions

Status: fixed for the conditional published-counter pilot. Empirical fitting
requires the exact protocol hash and the separate three-role pre-fit readiness
record; source-only qualification is not itself model-fit readiness.

## Question and information condition

Do charted serve directions improve full-cohort forecasts beyond the existing
R5 `all_inputs_spline_C0.01` model and matched chart-exposure controls?
This is a conditional historical-source experiment. Git publication timing is
assumed, not independently archived. No market features or current-event
outcomes are introduced. All 36,421 development targets, the 2,588 2023 rows,
threshold .5 and original T−21 convention remain unchanged. Reused 2023 and
development gates are exploratory; 2024–2025 remain sealed.

## Fixed source policy

Use the metadata-path commit history only through the largest development
cutoff (2023-10-16 00:00 UTC). Snapshot availability is the later of declared
author and committer times. For each target separately, choose the latest such
snapshot at or before its own nominal tournament date minus 21 days, interpreted
at 00:00 UTC. Ambiguous equal-time snapshots are rejected. This conservative snapshot sequence need not include every
aggregate-only update. Metadata and ServeDirection must come from that same
SHA; a missing file cannot be replaced by a later version. Hash all source bytes.

Retain only historical chart dates at or before that query cutoff and the
snapshot's UTC calendar day. Postdated charts are quarantined. Match to
2006–2023 Tour history without scores or outcomes: normalize ASCII key names
by case and whitespace, require the unordered pair and round to match, and
require source nominal date ≤ chart date ≤ nominal date + 20 days. Require a
unique candidate before checking surface and a fixed explicit event-name
dictionary. An Olympics chart must not match a nearby Cincinnati semifinal
just because its players and round agree. Unknown or incompatible events are
quarantined. Never construct a future-informed
alias table. Reject malformed CSV, missing key fields, conflicting metadata,
nonunique identities and surface conflicts. Exact duplicates are collapsed
with provenance; conflicting aggregate rows reject the entire chart. Total
rows must be structurally consistent with their components when present.

The only modeled measurements are each player's Total deuce/ad × wide/body/T
integer counts. Their documented intent is the **final recorded serve on a point**, including
a direction-coded second-serve double fault; they are not all serve attempts
or only serves in play. Earlier first faults on points with a second serve do
not contribute directional counts to this Total. Unknown directions are absent
from the conditional composition. The bounded 2018 point reconstruction has
known residual mismatches; use the provider's published counters as observed,
without silently repairing them or claiming every chart was point-certified.
In particular, a later snapshot's mismatch list must not remove earlier rows.
Numerical semantic checks, those discrepancies and the conditional decision
must be recorded before fitting. Time and identity rules remain hard gates.

## Fixed features

Use all qualified historical charts in the selected snapshot, weighted by
`2 ** (-(cutoff - chart_date).days / 728)`. For each deuce/ad three-category
distribution, add a uniform prior with total mass 30 (10 per direction).
These are pragmatic fixed choices, not paper-estimated optimal parameters.
No window/prior grid is allowed. Missing profiles equal the uniform prior.
Prior-only new fields do not guarantee identical old-model probabilities:
the augmented pipelines refit their shared coefficients on the same training
rows. Report coverage separately from this global coefficient effect.

Seven odd exposure fields are A−B differences in log1p raw chart count,
log1p effective chart weight, log1p decay-weighted deuce opportunities,
log1p decay-weighted ad opportunities,
log1p days since the latest chart (capped at 3,650, also the missing fill), and
two court-specific zero-opportunity indicators. Two even fields are the sum
of per-player log1p effective chart weight and the indicator that both players
have positive total directional opportunities. The coverage model adds those
seven odd fields and three fixed interactions: overall K32 Elo × exposure sum,
log-rank difference × exposure sum, and overall K32 Elo × both-available.

The direction model adds five odd fields: wide and T probability differences
for deuce and ad, and the difference of mean deuce/ad Shannon entropy.
Body probability is redundant and omitted. Entropy measures marginal
composition, not tactical unpredictability or causal serve effectiveness.
No handedness interaction, surface-specific chart profile, error-rate feature,
direction-specific win rate, player embedding or extra learner is fitted.

All old 326 input values remain bitwise unchanged. The same required 199 old
inputs, 188 odd terms, nine splines and fourteen old interactions are retained.
Additions are linear odd terms or the three declared coverage interactions;
no new spline knots. New preprocessing fits only each year's training rows.
The old model has design width 256, coverage 266, direction 271.

## Fitting and selection

Fit the three structures for 2020, 2021, 2022 and 2023: twelve global fits.
Reuse the original pre-year purged masks, C=.01, three-year weights,
shape/interaction weights .3 and original deterministic optimizer. Reject
nonconvergence; do not silently change recipes. The old-control probabilities
must reproduce the saved R5 control within 1e−10 with no class changes.

The exact selection set is the three new structures plus the existing R4
probability recommendation. On 2020–2021, require loss no more than R4+.005,
then maximize integer correct count, minimize log loss, and use lexical name
only for an exact tie. That early choice must gain at least 13 correct on all
2,528 2022 rows, again with loss ≤R4+.005. Separately record the pooled
2020–2022 single-model choice by the same ordering. If the early procedure
passes, recommend the pooled choice; otherwise retain R4. Freeze all choices
and their hashes before fitting/scoring new 2023 candidates. No mixture search.

Report every candidate on all original targets, paired coverage-vs-old and
direction-vs-coverage changes for each year, and exploratory date-block
intervals in 2023. A coverage gain alone is not evidence for directional
content. No individual 2023 errors are used to select sources or feature rules.
The numeric goal is at least 1,812 correct; a failed round never completes it.

## Required checks and delivery

Before fitting: independently check source snapshot choice and identity joins;
verify semantic examples, duplicate handling, old-field preservation,
prior-only fallback, A/B exchange, row permutation, batching, future-snapshot
and future-chart poisoning, and exact selector cohorts. Record explicit
readiness acknowledgements and bind the implementation/protocol hashes.

Save each year's estimators, required feature matrices, source/qualification
ledgers, OOF and 2023 predictions, exact selections and all failures. Audit the
new source/features and saved probabilities independently after fitting;
reloading is not optimizer replay. Publish an executed notebook/report,
comparison table, limitations and reproduction/inference commands in the
existing draft PR. The independent final test remains another authorized stage.
The new inference bundle returns the three experimental structures. If the
gate retains R4, its formal forecast continues to use the previously frozen
R4 model/interface; a new experimental column must not be relabeled as R4.
