# Round 15 proposal review: historical set order

Status: **evidence and design proposal, not a fitted-model protocol or fit authorization**. Research agent, 2026-11-29 UTC (28 November local time). The reviewer did not originate F15-2. Initial independent proposals were shared before peer discussion and literature searching; the fourteen previous rounds are known anchors. This review follows scientific-brainstorming and nature-academic-search. No new empirical fit, individual 2023 error inspection, or final-test access was performed.

The fixed target remains all 2,588 matches in 2023, threshold .5, with history eligible at each row's T−21. The original 326 fields remain unchanged. Repeated 2023 and development comparisons remain exploratory; 2024–2025 stay sealed. Market information is a separate condition. The narrowed question is whether **past complete-match path information** improves later prematch forecasts beyond the same matches' unordered set win/loss multiset, terminal result, format, length and exposure—not whether a player's current-match momentum can be observed before that match. The adopted compact controls do not fully adjust game or point margins.

## Assessment before a protocol

A bounded paired experiment is reasonable **if source and algebra checks pass**, but the evidence does not predict a large gain or establish a persistent psychological trait. The strongest rival is that a path statistic re-encodes strength, match duration, match format and the rule that play stops when one player has won enough sets. A second rival is noisy player-specific exposure: only certain matches provide a meaningful order contrast. A third is that any genuine within-match response dissipates long before a T−21 historical feature could help a new match.

The coordinator's post-discussion revision—exactly centering observed transitions against all prefix permutations while preserving the final set—is substantially more discriminating than a single shuffled sequence alone. It still supplies a **constructed predictive control**, not random assignment or a causal identification strategy. The published studies below do not test this proposed historical feature, this lag, or this cohort.

## Three primary papers: support and substantial limits

1. **Magnus and Klaassen (1999), “The final set in a tennis match: four years at Wimbledon,” Journal of Applied Statistics 26(4), 461–468.** [Author's full paper](https://www.janmagnus.nl/papers/JRM047.pdf), [DOI](https://doi.org/10.1080/02664769922340). Section 5 and Table 3 directly challenge the assumption that winning the penultimate set confers a deciding-set advantage. Among 51 men's deciding sets, the estimated probability that the fourth-set winner subsequently wins the fifth set is 50.2%, standard error 7.0 percentage points (the same winner in both sets, not a fixed player's joint probability of winning both). This is weak precision and cannot establish equivalence or rule out small effects. The paper also emphasizes that reaching a deciding set does not erase the prior strength difference. Its older grass-court sample is a useful counterexample, not a universal finding for modern best-of-three tennis. The scanned author's PDF was read through OCR; the relevant page, printed p.466, was also visually inspected to verify the figures and qualification.

2. **Depken, Gandar and Shapiro (2022), “Set-level Strategic and Psychological Momentum in Best-of-three-set Professional Tennis Matches,” Journal of Sports Economics 23(5), 598–623.** [Publisher record and DOI](https://doi.org/10.1177/15270025221085715), [author-hosted full manuscript](https://drive.google.com/file/d/1OulgM6Hr4Qgx-AFFKFgqavW3U9e8eNmi/view), linked from [Shapiro's research page](https://sites.google.com/view/dmitryshapiro/research). The December 2021 manuscript analyzes 66,262 ATP/WTA matches from 2002–2020, using closing odds as an ability proxy and a strategic contest benchmark. First-set winners underperform that benchmark in the second set; third-set order evidence weakens after adding controls and varies with relative ability. The conclusion explicitly notes unmodeled effort/fatigue carryover. Thus order need not have a universally positive sign. This is not a strictly lagged prematch forecast test, and its odds-based adjustment cannot silently enter our pure-history inputs. “Psychological” interpretations depend on the benchmark's assumptions; residual association is not automatic proof of that mechanism.

3. **Klaassen and Magnus (2001), “Are Points in Tennis Independent and Identically Distributed? Evidence From a Dynamic Binary Panel Data Model,” JASA 96(454), 500–509.** [Author's full paper](https://janmagnus.nl/papers/JRM057.pdf), [DOI](https://doi.org/10.1198/016214501753168217). Sections 1–3 distinguish actual serial dependence from apparent dependence induced by heterogeneous player quality. Their Wimbledon 1992–1995 analysis rejects IID but describes departures as small enough that IID remains useful in many applications. Show-court coverage and imperfect selection weights are explicit limitations; tiebreak points are omitted. This supports a careful non-IID question and a strength-adjusted control, but neither point-level dependence nor statistical significance establishes useful set-order forecasting across separate matches. The 1999 and 2001 papers share authors and related Wimbledon data, so they are not independent replications.

The combined evidence is mixed: legitimate within-match dependence can exist, while strength heterogeneity, strategic incentives and selection can create or reverse apparent momentum. None of these papers establishes a 70% prematch benchmark comparable to this project.

## Exact control algebra and a strong degeneracy example

For one player in a complete historical match, let the ordered set outcomes be `z_1,...,z_n`, with win=1 and loss=0. Let `k=n−1`, `r=sum(z_1,...,z_k)`, `s=k−r`, and terminal outcome `t=z_n`. Count adjacent transitions `N_WW` and `N_LW` over the entire sequence, including the transition into the fixed terminal set.

Uniformly permuting the nonterminal prefix gives, for `k≥1`:

```
E[N_WW | unordered prefix, t] = r(r−1+t)/k
E[N_LW | unordered prefix, t] = s(r+t)/k
R_WW = observed N_WW − E[N_WW]
R_LW = observed N_LW − E[N_LW]
```

The internal-prefix contributions are `r(r−1)/k` and `sr/k`; the last-transition contributions are `rt/k` and `st/k`. These are expectations of **counts**, not already-smoothed conditional probabilities. With a properly completed first-to-two/three match, neither player has reached the required number of set wins before the final set, so every permutation of that same prefix remains a legal stopping path. A stand-alone exhaustive arithmetic check covered all **26** valid binary completion paths for best-of-three and best-of-five, confirming both expectations against enumeration within 1e−12. This was synthetic algebra, not a new empirical test count.

The following best-of-three counterexample must survive implementation and interpretation:

| Player's completed path | Match result | `R_WW` | `R_LW` |
| --- | --- | ---: | ---: |
| WW | Win | 0 | 0 |
| LL | Loss | 0 | 0 |
| LWW | Win | +.5 | 0 |
| WLW | Win | −.5 | 0 |
| WLL | Loss | 0 | −.5 |
| LWL | Loss | 0 | +.5 |

Consequently, in best-of-three tennis these fields mostly encode the first/second-set path **conditional on reaching a decider and the historical match result**. They are not two general measures of streak persistence. More generally, `N_WW + N_LW = total set wins − first-set outcome`; after centering, their sum is `r/k − z_1`. The two features share a deterministic boundary constraint. Keeping a final-set-fixed pseudo-order does not remove this limitation; it controls it.

The correct falsifying comparison is real residuals versus both unordered controls and same-capacity pseudo residuals. Real and pseudo fields should share eligible observations, zero cases, shrinkage, window and opportunity denominators. A single fixed hash seed is an auxiliary negative control, not a random experiment, a permutation p-value or an exhaustive uncertainty calculation. The exact expectations above, rather than a favorable seed, supply the central null reference. A/B exchange must use the same permutation of set positions and then complement outcomes, rather than seed separately by player or winner. Permuting complete set-game tuples preserves the score multiset and fixed terminal set, but this alone does not make game margins explicit regression controls.

## Smallest informative field design

Retain the proposed four structures—original, unordered controls, unordered plus real residuals, unordered plus fixed pseudo residuals—with one existing learner/specification. No C, seed, half-life, threshold or mixture grid is justified by this review. The formal protocol owner still has to freeze precise field names, priors and selection before any fit.

After independent review, the coordinator narrowed the unordered block to **18 fields**, all from the same eligible historical matches:

- Ten log-exposure fields for format × completed length × that player's historical match result: best-of-three lengths 2/3 and best-of-five lengths 3/4/5, each split by win/loss.
- Eight common fields covering parsed/unparsed exposure, historical set/match success, exact expected WW/LW rates, and previous-win/previous-loss opportunity counts. Within a match those transition opportunities are `r` and `s` and do not depend on prefix ordering.

Adding two real residual fields and two pseudo residual fields yields **22 new columns total**; real and pseudo models each use only their own pair plus the same 18 controls. This supersedes the reviewer's initial suggestion to add explicit game-margin controls. No new game-quality fields are requested here. The resulting estimand is narrower: incremental historical path encoding conditional on set W/L multiset, terminal result, length and format. Existing 326 inputs contain score-related summaries, but that is not full conditioning on each source match's game/point margins. Residual quality, fatigue, opponent and selection explanations therefore remain. A target's own score or number of sets is never available.

Only two order residual summaries need be added initially. A defensible form is a decayed sum of per-match `R_WW` or `R_LW`, divided by the corresponding decayed opportunity count plus one fixed prior strength. Center each **historical match before aggregation**. Do not first pool all sets and then compute a single expectation: that loses the stopping/format conditioning. Include common opportunity controls in real and pseudo designs, retain zero-history rows, and construct player A minus B fields with the existing parity contract. This is a proposal for a compact statistic, not a newly validated posterior or a claim of causal resilience.

Report the fraction of historical observations with possible nonzero residuals separately by best-of-three/five and length, and the fraction of targets with eligible information. These are coverage diagnostics; do not score only deciding-set specialists or replace the full-cohort denominator. If unordered controls improve but real order does not beat them, the result supports richer historical measurement, not order. If pseudo matches real, added capacity or incidental partitioning remains an adequate explanation. A positive exploratory difference does not demonstrate psychological momentum or transfer to final testing.

## Source and leakage gates before fitting

The existing score code already supplies a useful starting gate: [paper_margin_features.py](../../scripts/paper_margin_features.py) parses full set tokens, ignores tiebreak annotations as extra games, requires a valid best-of-three/five result, and rejects continuation after a winner is decided. It then discards order into game/set shares. [margin_targets.py](../../scripts/margin_targets.py) likewise uses whole-match performance targets. Thus the proposed ordered observation is distinct from these implementations, but it must not relax their identity/completion rules.

1. Open only pinned development-year annual files; filter the approved history universe before accessing any outcome-bearing row. Join uniquely to the cleaned inventory using the existing corrected identity/date/surface/winner logic. Raw scores are in the match winner's orientation, so explicitly convert both players' paths. Do not infer orientation from which player has a higher rank or from lexical order.
2. Validate the entire score grammar, total set wins, final-set winner and first stopping time. Parenthesized tiebreak annotations must occur only on eligible tiebreak set scores. Distinguish complete advantage sets from ambiguous match-tiebreak or shortened-format tokens. Preserve RET/W/O/unsupported reasons in a source ledger; do not silently truncate incomplete text into a plausible complete sequence. A new source omission cannot remove a target. Actual source coverage and any exception policy must be agreed before fitting, rather than assumed from the old parser's existence.
3. Query every training and validation row using its own inclusive T−21 history cutoff. Nominal tournament-start dates retain the project's existing conservative convention; they are not reconstructed match-completion timestamps. All same-date historical rows are order-independent outside the within-match set sequence. This is different from Round 13's knockout-match ordering and Round 7's current-event information.
4. Never read the target's own raw score into its features. Earlier 2023 matches can affect later queries only once eligible under the fixed history rule; 2023 labels cannot select fields, priors, seeds or model settings. Full-feature preprocessing fits only the relevant purged training fold.
5. Test current/future-score poisoning, target permutation/batching, same-date stability, score-orientation exchange, exact control expectations, and all degenerate paths above. Bind source IDs/counts, unsupported reasons and original-326 invariance before model readiness. A fabricated legal path is not evidence that the actual parser is complete.

The present papers do not supply sample sizes or effect sizes for this forecast experiment. The usual repeated-development gate and 2023 comparison cannot be described as new confirmatory evidence. If the proposed controls fail or representation is algebraically redundant with their unordered block, revise before fitting or stop; do not rescue the idea by trying many sequence features.

## Short code-novelty check: A15-1 player × tournament residuals

A15-1 is **not an exact repeat** of [Round 8 venue](round8_venue.md) or [venue_features.py](../../scripts/venue_features.py): that branch estimates a common historical tournament serve/ace environment, then interacts it with player style or strength. [joint_point_model.py](../../scripts/joint_point_model.py) has a common tournament intercept and player-surface preferences, not player×tournament coefficients. [Round 12](round12_residual_state_protocol.md) has static/dynamic player residuals but no tournament-indexed player residual.

The genuine incremental candidate is a heavily shrunk **same-event player deviation after an honest strength adjustment**, with generic player/surface residual and same-event exposure controls. Repeating raw tournament win rates under a new name would mostly encode strong-player selection, favorable draws and repeated entries. Use the conservative `(year-stripped event ID, normalized name, surface)` identity; ID suffix alone is known unsafe. Name changes and venue moves remain limitations. Historical strength expectations must themselves be available before each source match if used as derived features, avoiding the double-use problem discussed in Round 12. Sparse yearly repeats and heterogeneous opponents make this a lower-priority reserve, not a source-ready fit approval.

## Search boundary and post-evidence reopening

The initial independent research ideas were L1 shared-coefficient drift and L2 touch-stage information. F15-2 was proposed independently by the features agent; the coordinator supplied the exact permutation-centering revision after discussion. This review does not claim blind generation of the set-order idea.

The bounded search used queries including `tennis momentum first set second set deciding set regression discontinuity paper`, `tennis set order momentum illusion conditional probability Markov selection bias study`, `The final set in a tennis match Magnus Klaassen pdf`, and `Are Points in Tennis Independent pdf Magnus Klaassen 2001`. Academic-search MCP tools were absent. The skill's OpenAlex fallback worked in the preceding independent candidate search; this targeted review used author/publisher pages and the Google Drive connector for the openly linked author manuscript. The 1999 author PDF timed out in web extraction but downloaded normally and was inspected locally; scanned text required OCR and page verification. Publisher full-text attempts for Page/Coates and the best-of-five Depken paper returned 403 and were not bypassed. The author-linked best-of-five manuscript was also readable, but the three records above form this review's bounded evidence set. No systematic-review or literature-gap claim is made.

An important excluded search result is [Goyal and Simonoff, arXiv:2009.05830](https://arxiv.org/abs/2009.05830). The primary arXiv page says it was withdrawn/removed because the submitter lacked the right to agree to the submission license; no PDF is available there. Its search-indexed positive abstract is **not** treated as verified full-text support. The notice does not establish scientific misconduct or refutation of its substantive claim.

After the evidence check, the proposal narrows from “momentum/late recovery” to **two stopping-rule-centered historical path descriptors**. This keeps the potential new observation while removing an unjustified stable-trait interpretation. The retained minority concern is that the dominant best-of-three component is nearly a recoding of deciding-match path, so even technically perfect implementation may add little beyond strength and unordered set outcomes. The finite design intentionally leaves game/point-margin confounding unresolved. The next action is source-only coverage and synthetic discrimination checks followed by a separately reviewed fixed protocol—not a new fit authorized by this document.
