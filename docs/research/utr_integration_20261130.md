# Historical UTR integration and fixed comparison

2026-11-30. User instruction: add UTR. The user subsequently confirmed that
they do not currently have a historical export or access channel. The adopted
scope is a working importer, historical matcher, fixed comparison runner and
data request list. Model adoption remains contingent on real observations.
[Source feasibility](utr_feasibility_20261130.md) is unchanged: no suitable
bulk historical export has been obtained. This is implementation of that
candidate, not a new brainstorming session or a claimed performance result.

## Input contract

`scripts/utr_features.py` loads a CSV with the columns below. All IDs must be
mapped without using match outcomes. Use strings to preserve leading zeros.

| Column | Meaning |
| --- | --- |
| `player_id` | Canonical ATP ID used in the project's target table |
| `utr_player_id` | Source UTR player ID; mapping must be one-to-one |
| `rating_time_utc` | Effective date/time of the official rating, timezone explicit |
| `published_time_utc` | When that version was available, timezone explicit |
| `rating` | Positive finite official verified singles rating |
| `rating_type` | Exactly `verified_singles`; no mixed singles/doubles/estimated values |
| `source_id` | Key in the export manifest's source dictionary |

The JSON manifest requires schema version 1, the CSV SHA-256, explicit
`historical_as_published` and `identity_mapping_verified` attestations, a
nonempty `permitted_use` description, and source URLs with historical
availability evidence. These fields document human/provider assertions; code
cannot establish their truth. Retrospectively recomputed ratings are not
as-published snapshots even if they have historical dates. Do not invent
timestamps to satisfy the format. Daily dates need a documented conservative
publication-time convention before import.

For each player and target, select the latest effective rating whose
publication time is no later than the cutoff, with effective time no earlier
than cutoff minus 365 days. A later-published revision is excluded. Preserve
every target, its index and its A/B orientation. Missing one or both ratings
sets the usable flag to zero; a zero difference is only a placeholder.

## Frozen first comparison

- Development cohorts: all 2,388 / 2,528 / 2,588 matches in 2021 / 2022 / 2023.
  No 2024–2025 target loading is enabled.
- Baseline: reconstruct normalized reciprocal opening odds from the pinned
  market linkage; retain the original R4 probability when odds are missing.
- UTR cutoff: nominal tournament start minus 21 days, at 00:00 UTC, for every
  historical training and evaluation row. This conservative stale-UTR
  condition does not assert that a quote was captured at that exact time.
  Both methods use identical opening quotes. A later-UTR experiment would
  require a separate documented information-time rule.
- One coefficient: `logit(p_A) = logit(p_opening_A) + beta * (UTR_A - UTR_B)`.
  Fit beta by mean binary log loss plus `0.5 * 0.01 * beta^2`. No intercept,
  odds coefficient, trend, reliability feature or parameter search. No
  automatic adoption based on the reused validation year.
- Correction applies only where both historical ratings and opening odds
  are available. Otherwise return the baseline probability exactly. This
  also preserves the original R4 fallback where opening odds are absent.
- Two chronological fits: evaluate 2022 using eligible 2021 rows; evaluate
  2023 using eligible 2021–2022 rows. Training tournament dates and linked
  provider-reported match timestamps must precede the earliest evaluated
  tournament minus 21 days. The provider timestamps retain their previously
  documented limitations; they are not independently certified completion
  times. Fit only on covered training rows, at least 20 with both classes and
  nonzero UTR differences. The minimum is an execution gate, not a claim of
  adequate statistical power.
- Threshold 0.5; report correct counts, accuracy and log loss on the complete
  cohorts and an explicitly labelled matched-coverage subset. Retain source
  selection and coverage. 2023 was already explored and remains exploratory.

## Run and inspect

```sh
.venv/bin/python -m scripts.check_utr --prepare-only --output /tmp/utr-request
.venv/bin/python -m scripts.check_utr --ratings /path/ratings.csv --manifest /path/manifest.json --output /tmp/utr-comparison
.venv/bin/python -m unittest tests.test_utr_features -v
```

Each output path must be new. Preparation writes identities/cutoffs without
outcomes, a header-only rating template, an intentionally incomplete manifest,
and `verification.json` stating `fit_calls=0` and `awaiting_historical_utr`.
Templates are not synthetic replacements for real observations.

With real inputs the runner writes source-selected rows, feature and coverage
tables, a pre-fit registry, two coefficient models in JSON, per-match
predictions, full/subset comparisons, and checks for exact fallback, A/B
symmetry and disk reload. No code downloads UTR, purchases access or requests
private account credentials. No existing archived results are overwritten.

Next dependency: a permitted, timestamped historical rating export covering
the development requests. Until then, the integration is implemented but no
UTR accuracy or improvement is available.
