# Independent MCP snapshot source review

This finite audit is complete; **MCP is not yet admitted as model input**. It extends the [historical snapshot precheck](mcp_historical_snapshot_feasibility.md) by actually reading one small aggregate family. It does not change Round 13, fit a model, inspect individual 2023 prediction errors, or open 2024–25 raw data. Machine-readable counts, URLs, hashes, and limitations are in [the independent review JSON](../../results/round13/mcp_snapshot_review.json).

## Material actually inspected

The complete male `charting-m-stats-ServeDirection.csv` was downloaded only at commit `4ae95cee9897b767d6e0b598b0e3345224db3fe0`, whose declared timestamp is 2018-11-26 14:59:59 UTC. It has 787,852 bytes and SHA-256 `c936b78816f4b9b6844f885e6090114af265df24f7d7338e7771586d8b4bc512`. Recomputed Git blob SHA-1 `63a29360b89aa739b8bd4a86acc21db990307875` exactly matches the cached commit tree. This pins content, not historical public availability. [Pinned aggregate](https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/4ae95cee9897b767d6e0b598b0e3345224db3fe0/charting-m-stats-ServeDirection.csv).

Same-commit metadata, README and tree were reused from the precheck cache. Metadata SHA-256 is `7ef96963c4848b753ae639bb32229b5bcb1e300076c32cb1cb3461a491fca5da`; README SHA-256 is `83d21a18a75eeba609c8e81fefa9dde83891566911e785d2e2a610159434530a`. Other actually read small files and exact URLs are recorded in the JSON. Temporary caches are not committed; refetch by those pinned URLs and verify hashes. No complete point file or second aggregate family was downloaded.

The README describes periodically updated, crowdsourced match summaries with mostly integer counts, and declares CC BY-NC-SA 4.0. It does not supply a complete denominator dictionary for this family. [Historical README](https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/4ae95cee9897b767d6e0b598b0e3345224db3fe0/README.md).

## Observed row semantics and defects

| Check | Actual result |
|---|---|
| Aggregate records | 8,718 physical rows; 8,706 distinct rows; 1,451 match IDs |
| Row labels | `1 Total`, `1 1`, `1 2`, `2 Total`, `2 1`, `2 2` |
| Totals | All 2,902 distinct match/player groups satisfy `Total = component 1 + component 2` for every numeric column |
| Duplicate aggregates | Shenzhen 2018-09-28 De Minaur–Dzumhur and St Petersburg 2018-09-19 Wawrinka–Khachanov each have two identical six-row blocks |
| Row widths | Header has 14 fields; 4,860 rows have 14 and 3,858 have 19; every overflow field is empty |
| Numeric payload | All inspected values are nonnegative integers |
| Metadata join | Every aggregate ID exists in metadata; 15 metadata IDs have no aggregate |
| Metadata duplicates | One identical Davydenko–Del Potro 2009 Tour Finals metadata duplicate, different from the two aggregate duplicate IDs |

Therefore summing `Total` and both components doubles counts, and deduplicating only metadata does not remove aggregate duplicates. Snapshot files are cumulative replacements, not additive releases. Exact duplicates can eventually be collapsed with a recorded rule; conflicting duplicates must remain rejected. No such cleaning has been admitted to a model here.

All metadata leading ID/name fields are ASCII, despite downstream encoding/quote defects already documented by the precheck. Seven ID/name differences are case-only. One additional row, physical line 1281, has an **empty Player 1** for the 1996 Wimbledon final; the composite ID contains Richard Krajicek, but automatically substituting it would be an unreviewed identity repair. Full CSV parsing is not certified.

Player 1 must not mean winner: the pinned Paris 2018 final metadata lists Djokovic first and Khachanov second; the primary historical match report identifies Khachanov as winner. This old outcome was consulted only to disprove a direction assumption, never to choose mappings or correct target labels. The metadata also says `Carpet`, whereas the existing 2018 target says `Hard`; this conflict remains unresolved and would block using MCP surface for that record. The web text was readable, but direct HTML retrieval returned 403, so no HTML byte hash or archived-page claim is made. No workaround was attempted. [Primary match report](https://www.tennisabstract.com/charting/20181104-M-Paris_Masters-F-Novak_Djokovic-Karen_Khachanov.html).

The aggregate's `1`/`2` ownership and second-token denominator semantics have **not** been independently verified against a numerical source table. The sum identities prove overlap; they do not prove that a token means a particular serve number or that directional counts include faults in the intended denominator. Current web reports' changing contextual tour/player averages must not become historical features.

## Identity and time boundaries

An outcome-blind exact-name probe used only season, name, ID, date, event and surface fields from existing targets, and limited the roster to 2009–2018. Of 405 distinct nonempty MCP names, case-folding and trimming produced 257 unique roster candidates, 148 unmatched and zero ambiguous candidates. These are **candidate links, not certified identity coverage**. No fuzzy alias, score, winner, or 2023 error was used. The roster is also not a per-row historical publication ledger. Require independent identity plus event/date/round compatibility before admitting a chart; preserve names, source orientation and ATP IDs in the eventual mapping ledger. Unknowns remain missing.

Git lets authors set both author and committer dates. A reachable SHA and its declared date therefore do not establish when GitHub first exposed that content. Unsigned versus signed commits does not remove this publication gap. An independently archived public upper bound would support a stronger claim; without it, any experiment must explicitly assume timely public Git publication and remain conditional, rather than claim strict archived as-of availability. [Official Git documentation](https://git-scm.com/docs/git-commit#_commit_information).

For **each training and evaluation target separately**, set its original cutoff to nominal tournament date minus 21 days. Choose a fully pinned repository snapshot whose accepted publication bound is no later than that cutoff, read metadata and the chosen aggregate from that same commit, and also reject charts with match dates after the cutoff. Never build historical training rows using a later fold-start or final-2022 snapshot. Match date is not chart publication date. Before the first admitted aggregate release, leave the new information missing; do not backfill older years. A metadata-path commit can supply a conservative same-commit snapshot, but it does not establish the latest aggregate change or the aggregate's first release.

## Smallest acceptable next step

1. Freeze the publication-assumption tier, cutoff/timezone convention and snapshot ledger before model work. The existing start-date probes do not certify the complete 2009–2022 training sequence.
2. Finish the **same single aggregate family** dictionary check: row owner, components, eligible opportunities, and a small hand-checked numerical example. Do not expand data families to evade this unresolved check.
3. Implement strict same-commit joins with exact-duplicate provenance, quarantine malformed/conflicting records, and independently certified player links. Test total/component double counting, reversed player order, unavailable older snapshots and post-cutoff corrections.
4. Report verified all-row coverage and opportunity counts before proposing a bounded experiment. Keep all original training/evaluation targets and explicit missing indicators. A matched availability/opportunity control is needed because chart selection itself is nonrandom.

The source route is feasible enough for these bounded checks, but **not ready for feature training**. No conclusion about incremental accuracy follows from metadata coverage. The JSON independently confirms the observed frozen Round 13 engine, runner and protocol hashes remain unchanged.

The final precheck addendum also pins the 2022 fold-start candidate to `79fc7a739c77e7d2897ad161626b00baedf3139b` before its 2021-12-13 cutoff. This reviewer independently checked its metadata/README/tree cache hashes, but did not download a second aggregate body or certify all intermediate training snapshots. Version changes and later corrections must remain confined to their own snapshot.
