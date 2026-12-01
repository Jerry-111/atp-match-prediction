# Multiple-bookmaker input: bounded feasibility update

**Authenticated follow-up:** the 18 planned historical queries have now run.
16 return odds, 15 return both Pinnacle and Marathonbet in at least one source
match group. Acquired 994/1,107 quote-update records respectively, not match
counts. Actual responses require both flat and keyed-shape parsing; corrected
availability analysis does not certify identities, orientation or timing.
Two additional metadata requests (one HTTP 400, one successful day request)
bring the request total to 20, with 30 remaining in the free daily quota at
the last response. No new fit or final-test evaluation. See the updated
[source report](../../reviews/multibook_source_20261130/README.md).

Follow-up: user authorized implementation and chose free-only sources. The
[free-source preparation report](../../reviews/multibook_source_20261130/README.md)
adds a verified documentation finding: Tennis API provides 50 free requests/day
with historical-odds endpoint access, subject to obtaining an account/key.
Timestamp-filtered feature code and an 18-request probe plan are prepared;
19 focused tests pass. No real additional odds or performance result exists
yet. Next dependency is the user's free API access, followed by source identity,
orientation and timestamp checks. This updates the access uncertainty below
without claiming the required coverage is proven.

2026-11-30. User idea: use odds from several bookmakers instead of only one.
Question: do other bookmakers add predictive information beyond the current
Pinnacle opening quote and historical correction? This is a feasibility check,
not a completed training experiment or permission to purchase a subscription.

## Located evidence

- Local `data/market-manifest.json` identifies Valuebetennis/Pinnacle as the
  only existing quote source, for 2021–2023; individual quote times are absent.
- [The Odds API tennis coverage](https://the-odds-api.com/sports/tennis-odds.html)
  lists Australian Open history from February 2021, Wimbledon from June 2021,
  French and US Open from 2020. The listed non-Slam ATP tournaments begin in
  2024 or later. It therefore does not establish full 2021–2023 ATP coverage.
- [Historical API documentation](https://the-odds-api.com/historical-odds-data/)
  describes bookmaker snapshots, 10-minute intervals from June 2020 and
  5-minute intervals from September 2022. Historical retrieval requires a paid
  plan. A snapshot at a selected time is not necessarily the true opening.
- [Tennis API historical odds documentation](https://docs.tennis-api.com/historical-odds-group)
  describes Pinnacle and Marathon quotes with recorded timestamps. It warns
  that first/last recorded prices need not be the actual opening/closing.
  The permitted year query range does not prove 2021–2023 data coverage.
  Retrieval requires an API key; coverage and usage rights remain unverified.

Searches on 2026-11-30: `site.the-odds-api.com historical tennis odds June 2020 bookmakers snapshots`;
`site.the-odds-api.com tennis odds API historical grand slam`. These are provider
documentation checks, not a comprehensive literature or vendor search. No API
credentials were used, data purchased, final-test outcomes downloaded, or
restricted tennis-data source/mirror retried.

## Candidate design and counterarguments

User-originated idea, implementation elaborated by the assistant. First compare
single-book versus equal-weight multi-book probabilities. Normalize each
bookmaker's paired A/B implied probabilities before combining them. Then test
one small extension with consensus deviation from Pinnacle, cross-book spread,
and available-book count alongside the existing historical correction.

Assumption: additional books contain complementary information. Alternatives:
prices duplicate the same signal, timestamps differ, or apparent gains arise
from coverage/sampling. A higher bookmaker count is not an independent sample
count. Do not combine one book's opening quote with another's late quote and
attribute the difference solely to bookmaker diversity. A synchronized
snapshot experiment needs a single-book control at the same snapshot, distinct
from the archived opening-price comparison.

Before fitting: establish paired odds, identity mapping without outcome-guided
choices, acquisition times, permitted use and coverage on the existing target
cohort. Keep missing-book matches with a declared baseline fallback and report
both full-cohort performance and matched-coverage diagnostics. Keep all 2,588
2023 targets; do not replace them with a Slam-only denominator. Freeze model
settings and timestamp rules before scoring; all reused 2023 results remain
exploratory. 2024–2025 stays sealed.

Decision: feasible modeling direction, data readiness unresolved. Criteria are
coverage, timing comparability, source access and incremental accuracy/log loss;
no numeric ranking or independent reviewer consensus is claimed. No new model
has been fitted. Next dependency is a permitted historical multi-book export
or authenticated source with verified 2021–2023 coverage. Do not infer expected
improvement from source availability alone.
