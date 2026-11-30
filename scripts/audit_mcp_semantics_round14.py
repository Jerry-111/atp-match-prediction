"""Source-only audit of the pinned 2018 MCP ServeDirection table; never fits a model."""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

PIN = "4ae95cee9897b767d6e0b598b0e3345224db3fe0"
BASE = f"https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/{PIN}/"
FILES = {
    "MatchChart 0.2.0.xlsm": "ae38b4992d0e690ffa73ccedf1d3b1ae99f28a7d4e78148a70b9551238ae3189",
    "charting-m-points.csv": "080addd8b94298cafe9e7765a8ab47ab8583bb63013f9b1ea8a032c626a105d5",
    "charting-m-stats-ServeDirection.csv": "c936b78816f4b9b6844f885e6090114af265df24f7d7338e7771586d8b4bc512",
    "charting-m-matches.csv": "7ef96963c4848b753ae639bb32229b5bcb1e300076c32cb1cb3461a491fca5da",
    "README.md": "83d21a18a75eeba609c8e81fefa9dde83891566911e785d2e2a610159434530a",
}
DIRECTIONS = ("deuce_wide", "deuce_middle", "deuce_t", "ad_wide", "ad_middle", "ad_t")
SCORES = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4}
RECIPES = ("raw_nonempty", "raw_trim", "stored_first_in", "stored_first_in_missing_second_fallback")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def court_side(row):
    """0=deuce, 1=ad; ordinary score parity or numeric tiebreak/supertiebreak parity."""
    parts = row["Pts"].split("-")
    if len(parts) != 2:
        raise ValueError("Invalid score")
    if row["TB?"] == "0":
        values = [SCORES[p] for p in parts]
    elif row["TB?"] in {"1", "S"}:
        values = [int(p) for p in parts]
    else:
        raise ValueError("Unknown tiebreak indicator")
    return sum(values) % 2


def selected_serve(row, recipe="raw_nonempty"):
    if recipe == "raw_nonempty":
        return (row["2nd"] or row["1st"]).lstrip("c")
    if recipe == "raw_trim":
        return (row["2nd"].strip() or row["1st"].strip()).lstrip("c")
    if recipe == "stored_first_in":
        return row["Sv2"] if row["1stIn"] == "0" else row["Sv1"]
    if recipe == "stored_first_in_missing_second_fallback":
        return row["Sv2"] if row["1stIn"] == "0" and row["Sv2"].strip() else row["Sv1"]
    raise ValueError("Unknown diagnostic recipe")


def direction_index(row, recipe="raw_nonempty"):
    direction = selected_serve(row, recipe)[:1]
    return court_side(row) * 3 + int(direction) - 4 if direction in {"4", "5", "6"} else None


def source_files(cache):
    records = []
    for name, expected in FILES.items():
        path = cache / name
        retrieved = None
        url = BASE + urllib.parse.quote(name)
        if not path.exists():
            with urllib.request.urlopen(url, timeout=60) as response, path.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            retrieved = dt.datetime.now(dt.timezone.utc).isoformat()
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise ValueError(f"Pinned source checksum mismatch: {name}")
        records.append({"name": name, "url": url, "bytes": len(data), "sha256": actual,
                        "git_blob_sha1": hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest(),
                        "retrieved_at_utc": retrieved,
                        "cache_note": "null retrieval means pre-existing, byte-verified local cache; not a historical publication timestamp"})
    return records


def workbook_instructions(path):
    """Read XML only. No Excel application or embedded macros execute."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as archive:
        strings = ["".join(x.itertext()) for x in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("s:si", ns)]
        cells = {}
        for cell in ET.fromstring(archive.read("xl/worksheets/sheet5.xml")).findall(".//s:c", ns):
            value = cell.find("s:v", ns)
            if value is not None:
                cells[cell.attrib["r"]] = strings[int(value.text)] if cell.get("t") == "s" else value.text
    assert "serve first" in cells["A5"] and "4 = out wide" in cells["A44"]
    return {"sheet": "Instructions", "xml": "xl/worksheets/sheet5.xml",
            "cell_references": {
                "A5": "Player 1 is the player serving first; Player 2 is the opponent.",
                "A29:A30": "First-in points are recorded in 1st; following a first fault, second serve/rally is recorded in 2nd.",
                "A44:A45": "4=wide, 5=body, 6=T on either court; 0=unknown direction.",
                "A47:A58": "Fault types and optional leading let code c are separately recorded.",
                "A201:A205": "R/S encode an unobserved whole point; P/Q encode point penalties."},
            "workbook_does_not_supply": "The aggregate ServeDirection generation implementation is not in this workbook audit."}


def load_aggregate(path):
    totals = {}
    with path.open(newline="", encoding="ascii") as stream:
        for row in csv.DictReader(stream):
            if not row["row"].endswith(" Total"):
                continue
            key = row["match_id"], row["row"].split()[0]
            values = [int(row[c]) for c in DIRECTIONS]
            if key in totals and totals[key] != values:
                raise ValueError("Conflicting duplicate Total")
            totals[key] = values
    return totals


def sample_summary(match_id, rows, totals, metadata):
    result = {"match_id": match_id, "metadata": metadata, "point_rows": len(rows),
              "first_point_svr": rows[0]["Svr"], "raw_csv_line_range": [rows[0]["_line"], rows[-1]["_line"]], "players": []}
    assert rows[0]["Pt"] == "1" and rows[0]["Svr"] == "1"
    for owner in ("1", "2"):
        points = [r for r in rows if r["Svr"] == owner]
        counts = [0] * 6
        valid = [0] * 6
        doubles = [0] * 6
        all_attempts = [0] * 6
        unknown = []
        double_examples = []
        for row in points:
            idx = direction_index(row)
            if idx is None:
                unknown.append({k: row[k] for k in ("_line", "Pt", "1st", "2nd")})
            else:
                counts[idx] += 1
                if row["isDouble"] == "TRUE":
                    doubles[idx] += 1
                    double_examples.append({k: row[k] for k in ("_line", "Pt", "Pts", "1st", "2nd")})
                elif (row["2ndIn"] if row["2nd"] else row["1stIn"]) == "1":
                    valid[idx] += 1
            for column in ("1st", "2nd"):
                char = row[column].lstrip("c")[:1]
                if char in {"4", "5", "6"}:
                    all_attempts[court_side(row) * 3 + int(char) - 4] += 1
        expected = totals[(match_id, owner)]
        assert counts == expected
        assert all(direction_index(r) == direction_index(r, "stored_first_in_missing_second_fallback") for r in points)
        assert [a + b for a, b in zip(valid, doubles)] == counts
        result["players"].append({
            "owner": owner, "name": metadata[f"Player {owner}"], "serve_points": len(points),
            "first_in": sum(r["1stIn"] == "1" for r in points),
            "second_attempts": sum(bool(r["2nd"].strip()) for r in points),
            "second_in": sum(r["2ndIn"] == "1" for r in points),
            "provider_total": expected, "manual_final_recorded_counts": counts, "all_six_equal": True,
            "denominator": sum(counts), "deuce_denominator": sum(counts[:3]), "ad_denominator": sum(counts[3:]),
            "known_successful_serve_only_counts": valid, "double_fault_final_direction_counts": doubles,
            "all_attempts_with_known_direction_counts": all_attempts,
            "unknown_final_direction_points": unknown, "double_fault_point_examples": double_examples})
    return result


def audit(cache):
    sources = source_files(cache)
    totals = load_aggregate(cache / "charting-m-stats-ServeDirection.csv")
    ids = sorted({k[0] for k in totals})
    # The initial two manual examples were fixed from physical aggregate order;
    # the later 2006+ check was separately requested in lexical/date order.
    initial_ids = list(dict.fromkeys(k[0] for k in totals))
    selected = initial_ids[:2] + [next(k for k in ids if k[:4] >= "2006")]
    assert selected[:2] == [
        "19751219-M-Davis_Cup_World_Group_F-RR-Bjorn_Borg-Jiri_Hrebec",
        "19780125-M-Pepsi_Grand_Slam-SF-Brian_Gottfried-Bjorn_Borg"]
    assert all(k[:4] <= "2018" for k in ids)
    selected_rows = {k: [] for k in selected}
    physical = {k: collections.defaultdict(lambda: [0] * 6) for k in RECIPES}
    unique = {k: collections.defaultdict(lambda: [0] * 6) for k in RECIPES}
    seen, duplicated = set(), collections.Counter()
    super_tb_rows, physical_count = 0, 0
    with (cache / "charting-m-points.csv").open(encoding="latin1", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            physical_count += 1
            if row["match_id"][:4] > "2018":
                raise ValueError("Source date beyond pinned historical audit")
            identity = tuple((k, str(v)) for k, v in row.items())
            duplicate = identity in seen
            seen.add(identity)
            if duplicate:
                duplicated[row["match_id"]] += 1
            super_tb_rows += row["TB?"] == "S"
            key = row["match_id"], row["Svr"]
            for recipe in RECIPES:
                idx = direction_index(row, recipe)
                if idx is not None:
                    physical[recipe][key][idx] += 1
                    if not duplicate:
                        unique[recipe][key][idx] += 1
            if row["match_id"] in selected_rows:
                selected_rows[row["match_id"]].append(dict(row, _line=line))
    # Parse only the three fixed physical metadata lines. An unrelated malformed quoted
    # field in this historical metadata file prevents treating its whole CSV as certified.
    metadata = {}
    with (cache / "charting-m-matches.csv").open(encoding="latin1", newline="") as stream:
        header = next(csv.reader([next(stream)]))
        for line in stream:
            if line.split(",", 1)[0] in selected_rows:
                values = next(csv.reader([line]))
                assert len(values) == len(header)
                metadata[values[0]] = dict(zip(header, values))
    comparisons = []
    for name, collection in (("physical_raw_rows", physical), ("exact_duplicate_rows_collapsed", unique)):
        for recipe in RECIPES:
            mismatches = [{"match_id": key[0], "owner": key[1], "provider": value,
                           "reconstructed": collection[recipe][key],
                           "difference_provider_minus_reconstructed": [a-b for a,b in zip(value,collection[recipe][key])]}
                          for key, value in sorted(totals.items()) if value != collection[recipe][key]]
            comparisons.append({"row_policy": name, "recipe": recipe,
                                "groups": len(totals), "exact_groups": len(totals)-len(mismatches),
                                "unmatched_groups": len(mismatches),
                                "unmatched_matches": len({r["match_id"] for r in mismatches}),
                                "absolute_count_discrepancy": sum(sum(abs(v) for v in r["difference_provider_minus_reconstructed"]) for r in mismatches),
                                "mismatches": mismatches})
    return {
        "audit_type": "source semantics only; no model fit or 2023 evaluation", "snapshot_sha": PIN,
        "sources": sources, "instructions": workbook_instructions(cache / "MatchChart 0.2.0.xlsm"),
        "selection_rule": "first two distinct match IDs in physical aggregate file order (fixed before raw inspection), plus lexically earliest aggregate match ID from 2006 onward; no match outcome selection",
        "direction_column_order": list(DIRECTIONS),
        "samples": [sample_summary(k, selected_rows[k], totals, metadata[k]) for k in selected],
        "readme_irving_example_present_in_aggregate": any("20150321-M-Irving" in k for k in ids),
        "full_snapshot_diagnostic": {"physical_point_rows": physical_count, "unique_complete_point_rows": len(seen),
                                    "duplicate_point_rows_by_match": dict(duplicated), "super_tiebreak_rows": super_tb_rows,
                                    "comparisons": comparisons,
                                    "interpretation": "Diagnostic alternatives are not an empirically certified aggregate generator; unresolved differences are not silently repaired."},
        "semantic_conclusion": {
            "verified_on_fixed_samples": "Total six directions count known final-recorded serve direction per service point: successful first serve, otherwise second attempt, including second-serve faults. Earlier first-serve fault direction is excluded.",
            "denominator": "sum of provider Total direction counts (or sum of each court's three counts); not all serve attempts, all successful serves, or all service points",
            "unknown_direction": "Unknown direction/unknown whole point does not receive a six-direction bucket; missing is not direction zero.",
            "owner": "row prefix 1/2 indexes metadata Player 1/2 (first server/opponent), not winner/loser; three samples' Svr=1 first point independently agrees",
            "qualification": "Semantic READY for bounded provider-count features with explicit data-quality limitations; NOT full-source arithmetic/identity/publication certification.",
            "unresolved": "Some aggregates do not reproduce under any inspected simple recipe; no manual outcome-based fixes, no errors efficiency, no certified subcomponent interpretation."},
        "coordinator_decision": {
            "scope": "Bounded conditional pilot authorized; this audit does not fit it or certify every published counter.",
            "measurement": "Use the original snapshot's published Total counters. Final-recorded serve direction is the author-notation-supported interpretation with known exceptions, not a claim of perfect reconstruction.",
            "no_repairs": "None of the diagnostic recipes replaces provider counts. The fallback diagnostic is not adopted.",
            "no_later_quality_backfill": "Do not use this 2018 mismatch-ID list to exclude rows in earlier snapshots: that would inject later data-quality knowledge.",
            "hard_gates": "Per-target snapshot availability, T-21, identity, orientation and structural validity remain mandatory; future snapshots and sealed final-test rows are forbidden.",
            "stop_condition": "Evidence of widespread or systematic direction/owner reversal would block use; no score-dependent changes are permitted."},
        "literature": [
            {"title": "The analysis of serve decisions in tennis using Bayesian hierarchical models", "authors": "Peter Tea; Tim B. Swartz", "online_year": 2022, "issue_year": 2023,
             "doi": "10.1007/s10479-021-04481-7", "publisher": "https://link.springer.com/article/10.1007/s10479-021-04481-7",
             "primary_full_text": "https://www.sfu.ca/~tswartz/papers/tennis1.pdf", "local_pdf_sha256": "1a983f38244d8a38592511a85c90f87185f5d5c9e6f1f35beaca592722770800",
             "read_sections": ["2 data and imputation", "3 multinomial models", "4.1/4.3 comparisons and interactions", "5 limitations"],
             "scope": "Direction prediction from 2019/2020 Roland Garros; not prematch match-winner prediction; intended directions include imputed net faults, unlike the audited Total mixture."},
            {"title": "Minimax Play at Wimbledon", "authors": "Mark Walker; John Wooders", "year": 2001,
             "doi": "10.1257/aer.91.5.1521", "publisher": "https://www.aeaweb.org/articles/pdf/doi/10.1257/aer.91.5.1521",
             "primary_full_text": "https://www.johnwooders.com/papers/WimbledonAER.pdf", "local_pdf_sha256": "bba111100ea85fda1ab0bec212518be9d7b85fdf3182f06ded04117d92f1c6f0",
             "read_sections": ["III selected ten-match sample", "IV direction win-rate equality", "V serial independence"],
             "scope": "First-serve direction including first faults and ultimate point outcomes; center directions omitted. Evidence against interpreting a popular direction as universally stronger."}],
        "search_boundary": {"skill": "nature-academic-search multi-source-search/citation verification", "academic_mcp": "not available",
                            "fallback": "web discovery, then publisher metadata and author-hosted primary full texts; bounded non-systematic search",
                            "queries": ["Walker Wooders 2001 Minimax Play Wimbledon pdf tennis", "tennis serve placement direction point outcome primary research article", "The analysis of serve decisions tennis Bayesian hierarchical models"],
                            "not_retried": ["TandF 10.1080/02640414.2016.1183805 full text returned403; excluded from substantive evidence", "earlier Paris chart direct HTML403; no retry", "no current MCP HEAD or 2024/2025 match source"]},
        "script_sha256": digest(__file__), "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/atp-round14-semantic"))
    parser.add_argument("--output", type=Path, default=Path("results/round14/semantic_audit.json"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    result = audit(args.cache)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(args.output), "samples": len(result["samples"]),
                      "fixed_sample_counts_equal": all(p["all_six_equal"] for s in result["samples"] for p in s["players"]),
                      "audit_sha256": digest(args.output)}))


if __name__ == "__main__":
    main()
