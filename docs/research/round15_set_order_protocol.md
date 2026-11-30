# Round 15: historical set-result paths

This protocol is finalized before empirical fitting. The experiment asks
whether past set-result order, including first-set recovery patterns,
adds predictive information beyond the same historical unordered set-result
multisets, match results, formats, lengths and opportunity counts. It does
not identify psychological resilience, causal momentum or tactical adaptation.
All previous fourteen rounds are known. Reused 2020–2023 comparisons are
exploratory; the unchanged 2024–2025 final outcomes remain sealed.

## Source and timing

Keep all 36,421 original development targets, including all 2,588 fixed 2023
matches, their original A/B orientation and threshold .5. The original 326
input fields remain bitwise unchanged. Only pinned 2006–2023 Tour history
from the existing cleaned inventory and annual source files is eligible.
No new external source or current-match score is used as an input.

Each query is label-free and uses cutoff = nominal tournament date −21 days.
Use historical dates in [cutoff−1460 days, cutoff], inclusive, weighted by
2^(−age_in_days/728). These are fixed pragmatic settings, not paper-validated
optimal values. Every training row has its own cutoff, as does every query.
Source acquisition filters season, metadata identity and the maximum permitted
cutoff before inspecting a record's score/outcome payload; the feature stage
filters each player's records at that individual query's interval.

Validate raw/cleaned match identity, season, corrected nominal date, surface
and historical winner/loser agreement. Source mismatches fail closed. Missing
or unsupported score syntax remains an unparsed historical observation, never
removes a target, and contributes only to the shared missing-count control.
Preserve the existing original features even if the new parser rejects a
historical score that an earlier method accepted.

Parse conventional completed best-of-three/five scores from the match winner's
perspective. Require complete individual sets, exactly the needed winner's
sets, a final winning set and no continuation after either player clinches.
Accept ordinary 6-x/7-x, completed advantage sets and 13–12; long scores are
not truncated. Bracketed match tiebreaks, retirement/status tokens, partial
sets and unknown formats are unparsed. A parenthetical tiebreak-point
annotation is accepted only for 7–6/6–7 or 13–12/12–13. This is an explicit
syntactic/complete-score policy, not a complete reconstruction of every
event's historical scoring regulations.

Save each source match's original set-game tuples, the fixed pseudo tuple
order, terminal set, participant identities and per-side measurements.
Compute each player's counts from their own sequence; the loser's transition
residuals are not the negative of the winner's.

## Exact unordered expectation and fixed negative control

For a player's binary set-result sequence of length n, let k=n−1 be the
prefix length, r/s the numbers of prefix wins/losses, and t the terminal
win indicator. Over all permutations of that prefix with the terminal set
fixed:

    E[WW] = r(r−1+t)/k
    E[LW] = s(r+t)/k

The opportunities for a transition following a win/loss are exactly r/s,
unchanged by permutation. Enumerate all legal BO3/BO5 paths in synthetic
tests to check these expectations, legality, terminal/multiset preservation
and player exchange. Actual and expected counts are computed per source
match before historical aggregation.

The pseudo sequence uses one deterministic hash permutation of prefix
positions, with salt 158 and source match ID/position only. Both players
share the same permutation. It may be the identity; forcing a change could
make the BO3 negative control an invertible sign reversal. Do not search
seeds or choose permutations from scores, winners or target errors. Preserve
the complete set-game multiset and terminal tuple, not just the match winner.
This is a computational negative control, not randomized human exposure or
a permutation significance test.

There are 18 common odd input differences (A minus B):

- Ten log1p weighted counts for format × completed length × player's match
  result: BO3 lengths 2/3 and BO5 lengths 3/4/5, each won/lost.
- Log1p parsed and unparsed match counts.
- Set-win rate (weighted wins+10)/(weighted sets+20) and match-win rate
  (weighted parsed wins+5)/(weighted parsed matches+10).
- Expected next-set win rates after a win/loss:
  (weighted expected WW/LW+10)/(weighted corresponding opportunities+20).
- Log1p corresponding win/loss transition opportunities.

Two true-order fields aggregate weighted actual−expected WW/LW counts,
divide by corresponding weighted opportunities+20, then take A minus B.
Two pseudo-order fields use the identical formula and denominators with
pseudo counts. All 22 new matrix fields are antisymmetric; no additional
even-context interaction is introduced. Zero history gives neutral pair
differences; shared model refitting can still change those predictions.

The exact identity R_WW+R_LW = r/k − first_set_win limits interpretation.
BO3 straight-set sequences have zero residual; for three-set matches one
transition residual per player is identically zero. Much of the information
is therefore first-set/deciding-set path encoding. No claim of fully adjusted
game/point margins or stable psychological traits is justified. Report
parse rates, format/length counts, variable-prefix coverage and the actual
hash change rate without changing any rule based on those diagnostics.

## Learners and fixed selection

Four structures use the unchanged R5 `all_inputs_spline_C0.01` learner,
training populations, train-only transformations and three-year weights:

| Name | Added fields | Design width | Role |
| --- | --- | ---: | --- |
| original | none | 256 | exact old control |
| unordered | 18 common differences | 274 | composition/opportunity control |
| real_order | common + two true residual differences | 276 | path hypothesis |
| pseudo_order | common + two pseudo residual differences | 276 | report-only negative control |

No spline knots, C=.01, shape/interaction scales, solver tolerance, window,
prior, seed, mixture or threshold search is added. Each outer year
2020/2021/2022/2023 has four fits: 16 global optimization calls. Convergence
warnings or a failed original-control reproduction stop the run. Preserve
the original solver tolerance and do not elevate a one-match change into
strong general evidence.

Use original purged temporal masks and the same full OOF populations
(1214, 2388, 2528). Selection includes only original, unordered, real_order
and the existing R4 reference. Pseudo_order cannot become an adopted model.
Select on 2020–2021 by integer correct count, then lower log loss, then
lexical name, provided loss ≤ R4+.005. Its 2022 result must gain at least
13 correct and satisfy that loss guard. Separately choose the pooled
2020–2022 candidate by the same rule; adopt it only if the gate passes,
otherwise retain R4. Write and hash OOF predictions and the decision before
fitting or scoring the new 2023 models. Prior R5 accuracy and rank columns
are reported only and cannot enter selection.

Report all four forward results and five contrasts: unordered−original,
real−unordered, pseudo−unordered, real−pseudo, real−original. Retain full
cohort accuracy, correct counts, log loss, Brier, changed classifications
and the existing 2000-replicate date-block exploratory intervals. These
intervals do not correct the multiround search or all cross-date player
dependence. Passing a reused gate is not independent confirmation.

## Readiness, artifacts and handoff

Before any real fit: source/feature synthetic tests, full source-only smoke,
independent reconstruction, runner mock tests and explicit features/research/
audit acknowledgements must pass. Hash the final code, protocol, evidence,
source artifacts and readiness. Any necessary correction precedes fitting;
after fitting preserve frozen files and report deviations separately.

Save all 16 estimators, preprocessing, training identities, new feature matrix,
full OOF/2023 forecasts, gate, source lineage and environment. An independent
auditor checks raw source mechanics, all new features, frozen choices, manual
saved-model probabilities, transformations, gradients, symmetry and reloads.
Replaying optimization or independently rebuilding all old 326 fields is
outside that artifact audit and must not be claimed.

The inference bundle returns four experimental probabilities and does not
include a new R4 estimator. If R4 remains recommended, use its original
frozen interface. Source/feature rebuilding and model reproduction use
documented commands without opening final-year raw outcomes.

[Decision register](round15_decisions.md) ·
[Primary evidence and objections](round15_set_order_evidence.md)

## Pre-fit feasibility result

Before any empirical model fit, the source census contains 43,998 eligible
matches through the maximum cutoff 2023-10-16: 43,996 parsed and two retained
as unparsed because annotations appear on non-tiebreak scores. There are
16,930 variable-prefix matches and 9,461 matches whose binary path changes
under the single fixed hash permutation; no seed was changed. All 36,421
targets receive 22 finite fields. Among all 2,588 targets in 2023, 2,492 have
parsed history for both players, 2,586 for at least one, and 2,423 have
variable-prefix history for both. These are coverage counts, not accuracy.

Independent raw-source reconstruction agrees on all 87,996 player rows and
all coverage values. The 801,262 new scalar values agree within 1.78e−15.
Source/orientation/stop-rule/permutation checks and future-payload poisoning
pass. An audit-harness DataFrame batching error was corrected before
readiness; the first attempt and correction remain in
[feature_audit_execution.json](../../results/round15/feature_audit_execution.json).
Production source/features and source data were unchanged by that correction.
Runner review also corrected a CLI attribute name and added explicit source
audit final-seal flags before any fit. Existing tests pass 512/209 subtests
with eight optional-Torch skips; new tests pass 80/96 subtests. The combined
total is 592 tests and 305 subtests. Reviewer acknowledgements and final
hashes are recorded separately in pre_fit_readiness.json before launch.
