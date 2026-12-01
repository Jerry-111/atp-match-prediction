# UTR as an additional predictor: feasibility check

2026-11-30. User-originated question: can historical singles UTR add information
to the existing ATP prediction task, particularly beyond prematch odds?
Status: candidate, historical data not ready; no fit or accuracy gain measured.
This is a bounded, single-assistant evidence check, not an independent panel
review or a change to the adopted model. Existing 2023 results have already
been seen. No final-test outcomes were opened.

## Located evidence

- [Official calculation description](https://support.universaltennis.com/en/support/solutions/articles/9000151894-how-is-the-utr-rating-calculated-)
  describes a weighted rating based on up to 30 recent eligible matches within
  12 months, opponent rating differences and percentage of games won. It also
  describes a subscriber rating-history graph covering up to 365 days.
- [Official algorithm FAQ](https://support.universaltennis.com/en/support/solutions/articles/9000233354-faq-universal-tennis-rating-utr-rating-algorithm)
  describes daily recalculation. A current rating cannot stand in for the
  value that was available before a 2023 match.
- [Engage API documentation](https://www.utrsports.net/pages/engage-api-documentation)
  describes provisioned access and player-authorized ratings/profile reads.
  Its documented member endpoints cannot query arbitrary players and do not
  establish a bulk historical ATP rating export for our development years.
  [The API overview](https://www.utrsports.net/pages/engage-api) explicitly
  excludes bulk downloads and mass scraping; this route is not a ready source
  for the proposed historical experiment.
- Repository text/source checks located no existing UTR integration or UTR
  data manifest. This does not establish that no external archive exists.
  The existing [R4 score-weighted Elo work](round4_margin.md) already uses
  historical game/set scores; that is a different rating, not official UTR.

Sources checked on 2026-11-30 using official algorithm, rating-history and API
searches, plus a bounded search for historical UTR datasets. No complete usable
historical dataset was located. No account connection, purchase, restricted
endpoint access or contact with the provider was performed. The web searches
preceded full candidate formulation; no independent pre-search generation or
reviewer consensus is claimed.

## Candidate and counterargument

Proposal: first compare the frozen odds baseline with that same baseline plus
one historical UTR difference, UTR(A) minus UTR(B). If the underlying snapshots
support it, rating age, reliability and a fixed past-only trend are later
extensions, not an immediate parameter search. A UTR-only comparator would
help distinguish standalone prediction from information added beyond odds.

Assumption: UTR contains useful information not already captured by odds and
the existing historical predictors. Counterarguments: duplicated strength/form
signals, different information times, sparse coverage and retrospectively
revised ratings could explain an apparent gain. No expected percentage-point
improvement is assigned. An independently computed game-score rating would
be a separate proposal and must not be labelled UTR or presumed novel relative
to the existing score-based experiments.

## Readiness and smallest useful experiment

Criteria, in order: historically available inputs; outcome-independent player
mapping and adequate coverage; comparable prediction cutoffs; incremental
accuracy and log loss. These are qualitative gates, not scored rankings.

Obtain a permitted historical export covering the chosen training years and
2023, with player IDs, singles rating type/value, effective date, evidence of
availability at that date, and source/version provenance. Rating reliability
is useful when supplied. A historical date attached to a retrospectively
recomputed score is insufficient by itself. Do not interpolate from later
snapshots, backfill today's ratings or silently substitute year-end values.

For an odds comparison, freeze the odds condition and a common forecast
cutoff; use only UTR published by that cutoff. For the original T-21 task,
apply its stricter cutoff explicitly. Keep the fixed 2,588-match 2023 cohort,
declare baseline fallback for missing UTR, and also report a matched-coverage
diagnostic. Freeze the small feature set and fitting choices before running
the comparison. Reused 2023 evaluation remains exploratory; 2024-2025 remains
sealed. Next action is obtaining and auditing the historical export, not
training on contemporary UTR values.

Process: adapted individual feasibility workflow from the local
`scientific-brainstorming` skill; user owns the adoption decision. No numerical
ranking, multi-agent review, external approval or empirical validation of the
proposed increment is claimed.

Workflow attribution: Kassis, T., Agarwal, V., He, Y., Patel, D., and
Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural
Knowledge for Research Agents*. [arXiv:2609.00065](https://arxiv.org/abs/2609.00065).
Metadata and current revision were checked on 2026-11-30. This is provenance
for the workflow, not evidence for UTR's predictive performance.
