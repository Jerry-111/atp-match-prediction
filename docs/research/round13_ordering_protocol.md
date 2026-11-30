# Round 13: historical knockout-round Elo updates

Status: execution protocol fixed before fitting; the separate readiness record
binds reviewed code and tests. No Round 13 model fit or new validation score
informed this protocol. The previous goal turn
completed and delivered Round 12, then the initial Round 13 implementation
was interrupted by a usage limit before files or fits existed. The user has
explicitly requested resumption. This continues the retained, independently
generated ordering hypothesis in the [Round 12 decision record](round12_decisions.md),
not a new unconstrained model search. Prior results remain known anchors.

## Hypothesis and matched comparison

Existing core Elo computes every match in a nominal tournament-date batch
from the same pre-date ratings. For a completed knockout draw, its rounds
provide a partial order. Updating ratings between those rounds might better
represent the opponents met later in that historical draw. The strongest
rival is that this minor ordering change carries no useful forecast signal,
or merely changes effective update magnitude already handled by the learner.
Period batching is a legitimate modeling choice, not a discovered bug.

Use exactly two input versions and the exact frozen R5
`all_inputs_spline_C0.01` learner: `old_date_batch` and
`safe_event_round_batch`. Both keep 326 fields, the same 199 required model
inputs, 188 odd main effects, nine spline variables, 14 interactions and a
256-column design; C=.01, shape/interaction weights=.3 and three-year sample
weight half-life. There are eight global fits: two versions × 2020/2021/2022/2023.
Raw K32 probabilities for both update modes are additional descriptive
comparators, with no fitting, calibration or inclusion in model selection.
There is no K search, new surface model, blend or threshold search.

## Population and availability

Retain all 36,421 original development targets, including the unchanged
2,588 2023 targets and fixed .5 decision threshold. Use the original 44,164
completed, ranked Tour/major history rows from 2006–2023. The source is the
hash-bound published inventory, not a new sample of raw matches. Its final
test labels are redacted; the new loader additionally reads source/season
metadata first and parses full values only for Tour development rows.
Never open 2024–2025 raw outcomes. Future-year targets are rejected.

History remains available only through T−21 inclusive. Round order changes
how already eligible historical matches update ratings, not when matches
become available. All snapshots retain the original nominal day. No current
target-event results, actual match timestamps, fresh completion evidence,
target round feature or market input is added. Queries contain no target label.

## Exact update and fallback policy

Both modes start overall and surface Elo at1500, use scale400 and fixed
K16/K32/K64, with the original surface shrinkage20. Each full season/event
must have one nominal date and one surface; inconsistent metadata fail
closed rather than allow later event fragments to determine past updates.

For each date, first check whether a player appears in more than one event.
If so, keep the whole date in the original batch; event identifiers must not
invent chronology. Otherwise events have disjoint players and may be replayed
independently. Within a safe knockout event use the partial order
R128, R64, R32, R16, QF, SF, F. All matches within one round use pre-round
ratings, then their deltas apply together. Missing rounds/byes are allowed;
do not manufacture matches filtered out of the original history.

Any event with RR or unknown stages, repeated player within a round, or an
observed loss followed by a later knockout appearance keeps its entire
original date batch. Preserve every row and report fallback reasons/counts.
Eligibility is determined by source structure within that event/date, never
by forecast errors. Source identity collisions and invalid outcomes fail
closed. Metadata-only checks in the previous round found five mixed-RR
editions/180 rows and 1,112 purely knockout editions/43,984 rows; these are
provisional metadata counts, not assumed final eligibility after all checks.

Record win/count histories at their unchanged nominal day. The two form
residual families both continue to use overall K32 expected win probability;
the surface-form residual must not silently switch to a surface expectation.
Preserve the original date/full-match-ID accumulation order for statistics
where ordering otherwise changes floating-point summation.

## Feature lineage and control reproduction

Rebuild the complete 75-column old advanced block and compare it with the
R5 matrix at absolute tolerance1e−10, relative tolerance0. Also verify the
old format interaction. The old model input remains a bitwise copy of the
original326-field matrix, not the CSV-round-tripped rebuild.

Replace exactly21 columns in the new input:

- Twelve overall/surface/shrunk/blended Elo differences across the three Ks.
- Overall K32 mean and 90-day trend difference.
- Six overall/surface form residual differences at90/364/728 days.
- `format_elo_diff`, recomputed from unchanged best-of-five and new K32.

The other305 fields must remain bitwise unchanged. The learner then fits its
two Elo spline bases and six affected Elo/context interactions from each
branch's training rows. Existing independent Glicko, multilevel, WElo,
point and graph engines remain unchanged; this is a core-Elo update test,
not a claim to replace every rating system in the feature set.

Before interpreting the new branch, the old learner must reproduce all
6,130 original OOF and2,588 2023 `all_inputs_spline_C0.01` probabilities to
maximum absolute error1e−10 with zero class changes. Every fold fits its own
transform and coefficients using the original pre-year temporal mask/purge.

## Selection, freeze and evaluation

Selection candidates are exactly the two learned modes and the frozen R4
`previous_probability_recommendation`. On pooled2020–2021, retain candidates
with mean loss at most R4+.005; select the most integer correct predictions,
then lower loss, then lexicographic name. On all2,528 2022 matches, the early
choice must add at least13 correct versus R4 and keep loss at most R4+.005.
Separately record the same selection on pooled2020–2022. If the early gate
passes, recommend the pooled choice; otherwise retain R4. Write/hash both
decisions and OOF predictions before any2023 model fit or new score.

Evaluate all2,588 targets once for this frozen experiment, preserving every
candidate and comparator. Main mechanism contrast is learned round order
minus learned original order; raw K32's paired change is descriptive.
Report correct counts, accuracy, log loss, Brier and paired date-block
intervals, plus feature differences, classification changes, source fallback
counts and full fold populations. Reused2022/2023 and conditional intervals
remain exploratory after twelve rounds, not independent confirmation.

## Readiness and reproducibility

Before empirical fitting, test a hand-computable unequal-strength draw and
the null case of an equal-strength balanced knockout draw (ordering can
produce no difference). Require row/event permutation invariance, same-round
batching, all fallback types, source-year barriers, future/target-label
poisoning, A/B parity, all21 dependencies and the305-field invariant. Independent
review must acknowledge actual code readiness; bind protocol and source hashes
in a pre-fit record. Use a new empty output directory, never overwrite old runs.

Save eight fitted estimators, feature replacements and metadata, complete
OOF/2023 predictions, frozen choice, model/source hashes and notebook/HTML.
Independently reconstruct eligibility, core ratings and residual features,
transforms, probability calculations, selection and metrics. Clearly separate
reloading saved parameters from replaying optimizers or rebuilding all326
original features. Source and numerical limitations remain in the report.

The objective is still at least1,812/2,588 correct with valid timing and
audited reproducibility. A completed negative experiment does not complete
that goal. The final2024–2025 test remains sealed.
