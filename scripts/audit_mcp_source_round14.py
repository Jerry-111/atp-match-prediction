"""Independent, outcome-blind checks for the bounded MCP source route.

No production MCP parser, identity resolver or feature builder is imported.
Git dates support only the explicitly accepted publication assumption, not an
independent archive. This module performs no model fitting or scoring.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from bisect import bisect_right
from datetime import datetime, timedelta, timezone
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
META_HEADER = ('match_id', 'Player 1', 'Player 2', 'Pl 1 hand', 'Pl 2 hand',
               'Gender', 'Date', 'Tournament', 'Round', 'Time', 'Court',
               'Surface', 'Umpire', 'Best of', 'Final TB?', 'Charted by')
DIRECTIONS = ('deuce_wide', 'deuce_middle', 'deuce_t',
              'ad_wide', 'ad_middle', 'ad_t')
ERRORS = ('err_net', 'err_wide', 'err_deep', 'err_wide_deep',
          'err_foot', 'err_unknown')
AGG_HEADER = ('match_id', 'row') + DIRECTIONS + ERRORS
HISTORY_COLUMNS = ('source', 'season', 'match_id', 'tourney_id', 'tourney_name', 'tourney_date',
                   'surface', 'round', 'player_a_id', 'player_b_id',
                   'player_a_name', 'player_b_name')
ROUNDS = frozenset(('R128', 'R64', 'R32', 'R16', 'QF', 'SF', 'F', 'RR'))
SURFACES = frozenset(('Hard', 'Clay', 'Grass', 'Carpet'))
EVENT_POLICY_PATH = ROOT/'data/manual/mcp_event_aliases_round14.json'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def day(value):
    text = str(value)
    if re.fullmatch(r'\d{8}', text):
        return datetime.strptime(text, '%Y%m%d').date()
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}', text):
        return datetime.strptime(text, '%Y-%m-%d').date()
    raise ValueError('A calendar day in YYYYMMDD or YYYY-MM-DD is required')


def utc(value):
    result = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if result.tzinfo is None:
        raise ValueError('Commit timestamp must include a timezone')
    return result.astimezone(timezone.utc)


def canonical_name(value):
    if not isinstance(value, str) or not value.strip() or not value.isascii():
        raise ValueError('Nonempty ASCII identity fields required')
    return value.strip().casefold()


def event_key(value, policy):
    text = canonical_name(value)
    text = re.sub(r'[_-]', ' ', text).translate(str.maketrans('', '', "'."))
    text = ' '.join(text.split())
    if set(text.split()) & set(policy['blocked_tokens']):
        return None
    padded = ' '+text+' '
    if any(' '+phrase+' ' in padded for phrase in policy['blocked_phrases']):
        return None
    if text.endswith(' masters'):
        text = text[:-len(' masters')]
    return policy['canonical_aliases'].get(text, text)


def _physical_rows(payload, header):
    """Latin1 preserves ASCII CSV syntax; critical fields are checked apart.

    Multiline records and malformed quotes are quarantined, never silently
    repaired. Nonessential umpire/Court bytes need not be interpreted.
    """
    lines = payload.splitlines()
    if not lines:
        raise ValueError('Empty source file')
    actual = next(csv.reader([lines[0].decode('ascii')], strict=True))
    if tuple(actual) != tuple(header):
        raise ValueError('Unrecognized source header')
    for number, raw in enumerate(lines[1:], 2):
        leading = raw.split(b',', 1)[0].decode('ascii', errors='replace')
        try:
            text = raw.decode('latin1')
            field = r'(?:[^",\r\n]*|"(?:[^"]|"")*")'
            if re.fullmatch(field+r'(?:,'+field+r')*', text) is None:
                raise ValueError('malformed_csv_quotes')
            row = next(csv.reader([text], strict=True))
            for cell in row:
                if '\n' in cell or '\r' in cell:
                    raise ValueError('Embedded newline')
            yield number, leading, row, None
        except (csv.Error, ValueError) as error:
            yield number, leading, None, type(error).__name__


def independent_metadata(payload):
    records, duplicates, rejected = {}, [], []
    rejected_ids = set()
    raw_by_id = {}
    for line, leading, row, error in _physical_rows(payload, META_HEADER):
        reason = error
        if reason is None:
            try:
                if len(row) != len(META_HEADER):
                    raise ValueError('metadata_width')
                item = dict(zip(META_HEADER, row))
                mid, a, b = item['match_id'], item['Player 1'], item['Player 2']
                date = day(item['Date'])
                if date.year > 2023:
                    raise ValueError('future_chart_date')
                if (item['Gender'] != 'M' or not mid.startswith(date.strftime('%Y%m%d')+'-M-')
                        or canonical_name(a) == canonical_name(b)):
                    raise ValueError('invalid_chart_identity')
                suffix = '-'+a.replace(' ', '_')+'-'+b.replace(' ', '_')
                if not mid.casefold().endswith(('-'+item['Round']+suffix).casefold()):
                    raise ValueError('id_name_disagreement')
                canonical_name(item['Tournament'])
                if item['Round'] not in ROUNDS or item['Surface'] not in SURFACES:
                    raise ValueError('unknown_round_or_surface')
                if mid in raw_by_id:
                    # Nonkey text such as umpire/chart author does not change
                    # the admitted measurements. Critical identity must agree.
                    keys = ('match_id', 'Player 1', 'Player 2', 'Gender', 'Date', 'Tournament', 'Round', 'Surface')
                    previous = dict(zip(META_HEADER, raw_by_id[mid]))
                    if all(item[key] == previous[key] for key in keys):
                        duplicates.append({'line': line, 'chart_id': mid})
                        continue
                    raise ValueError('conflicting_metadata_duplicate')
                raw_by_id[mid] = tuple(row)
                records[mid] = {'chart_id': mid, 'chart_date': date.isoformat(),
                    'name_1': a, 'name_2': b, 'round': item['Round'],
                    'tournament': item['Tournament'],
                    'surface': item['Surface'], 'metadata_line': line}
            except (ValueError, KeyError) as error:
                reason = str(error)
        if reason is not None:
            rejected.append({'line': line, 'chart_id': leading, 'reason': reason})
            rejected_ids.add(leading)
    for mid in rejected_ids:
        records.pop(mid, None)
    return records, {'duplicates': duplicates, 'rejected_rows': rejected,
                     'rejected_ids': sorted(rejected_ids)}


def independent_totals(payload):
    """Check the entire one-family table, use Total exactly once per player."""
    values, occurrences, duplicates, rejects = {}, defaultdict(list), [], []
    bad_ids = set()
    padding_rows = 0
    for line, leading, row, error in _physical_rows(payload, AGG_HEADER):
        reason = error
        if reason is None:
            try:
                if len(row) > len(AGG_HEADER) and not any(row[len(AGG_HEADER):]):
                    padding_rows += 1
                    row = row[:len(AGG_HEADER)]
                if len(row) != len(AGG_HEADER):
                    raise ValueError('aggregate_width')
                mid, label = row[:2]
                date = day(mid[:8])
                if date.year > 2023 or mid[8:11] != '-M-':
                    raise ValueError('invalid_or_future_chart_id')
                if label not in {f'{p} {s}' for p in (1, 2) for s in ('Total', '1', '2')}:
                    raise ValueError('unknown_aggregate_row')
                if any(not re.fullmatch(r'\d+', value) for value in row[2:]):
                    raise ValueError('noninteger_or_negative_count')
                numbers = tuple(map(int, row[2:]))
                key = (mid, label)
                occurrences[key].append(line)
                if key in values:
                    if numbers == values[key]:
                        duplicates.append({'line': line, 'chart_id': mid, 'row': label})
                        continue
                    raise ValueError('conflicting_aggregate_duplicate')
                values[key] = numbers
            except (ValueError, KeyError) as error:
                reason = str(error)
        if reason is not None:
            bad_ids.add(leading)
            rejects.append({'line': line, 'chart_id': leading, 'reason': reason})
    totals, partial_components = {}, []
    for mid in sorted({key[0] for key in values} - bad_ids):
        required = [(mid, f'{p} Total') for p in (1, 2)]
        if any(key not in values for key in required):
            bad_ids.add(mid)
            rejects.append({'chart_id': mid, 'reason': 'missing_player_total'})
            continue
        complete = [p for p in (1, 2) if (mid, f'{p} 1') in values and (mid, f'{p} 2') in values]
        if len(complete) < 2:
            partial_components.append(mid)
        if any(values[(mid, f'{p} Total')] != tuple(a+b for a, b in zip(
                values[(mid, f'{p} 1')], values[(mid, f'{p} 2')])) for p in complete):
            bad_ids.add(mid)
            rejects.append({'chart_id': mid, 'reason': 'total_component_disagreement'})
            continue
        totals[mid] = tuple(values[(mid, f'{p} Total')][:6] for p in (1, 2))
    return totals, {'duplicate_rows': duplicates, 'padding_rows': padding_rows,
                    'incomplete_component_chart_ids': partial_components,
                    'rejected_rows': rejects, 'rejected_ids': sorted(bad_ids)}


def load_tour_metadata(path):
    """Read only metadata columns, excluding final-year payloads in pass two."""
    meta = pd.read_csv(path, usecols=['source', 'season'])
    keep = meta.source.eq('tour') & pd.to_numeric(meta.season).between(2006, 2023)
    lines = set(keep.index[keep].to_numpy()+1)
    return pd.read_csv(path, usecols=list(HISTORY_COLUMNS),
        skiprows=lambda line: line != 0 and line not in lines,
        dtype={'match_id': str, 'tourney_id': str, 'player_a_id': str, 'player_b_id': str})


class IndependentTourIndex:
    def __init__(self, frame, event_policy=None):
        self.index = defaultdict(list)
        self.event_policy = event_policy or json.loads(EVENT_POLICY_PATH.read_text())
        # Select years before touching names, dates, or any arbitrary payload.
        mask = frame.source.eq('tour') & pd.to_numeric(frame.season).between(2006, 2023)
        rows = frame.loc[mask, list(HISTORY_COLUMNS)]
        if rows.match_id.isna().any() or rows.match_id.duplicated().any():
            raise ValueError('Unique published Tour match IDs required')
        for r in rows.itertuples(index=False):
            date, season = day(r.tourney_date), int(r.season)
            if (float(r.season) != season or date.year > 2023 or
                not (date.year == season or (date.year == season-1 and date.month == 12))):
                raise ValueError('Historical season/date mismatch')
            a, b = canonical_name(r.player_a_name), canonical_name(r.player_b_name)
            if (a == b or pd.isna(r.player_a_id) or pd.isna(r.player_b_id)
                    or str(r.player_a_id) == str(r.player_b_id)):
                raise ValueError('Distinct known historical players required')
            self.index[(tuple(sorted((a, b))), str(r.round))].append({
                'match_id': str(r.match_id), 'nominal_date': date,
                'tourney_id': str(r.tourney_id),
                'tourney_name': str(r.tourney_name),
                'surface': str(r.surface), 'names': (a, b),
                'player_ids': (str(r.player_a_id), str(r.player_b_id))})

    def resolve(self, chart):
        a, b = canonical_name(chart['name_1']), canonical_name(chart['name_2'])
        date = day(chart['chart_date'])
        candidates = [r for r in self.index[(tuple(sorted((a, b))), chart['round'])]
                      if 0 <= (date-r['nominal_date']).days <= 20]
        # Surface cannot be used to break an identity/event ambiguity.
        if len(candidates) != 1:
            return None, 'no_match' if not candidates else 'ambiguous_match'
        r = candidates[0]
        chart_event = event_key(chart['tournament'], self.event_policy)
        if chart_event is None:
            return None, 'excluded_event'
        if chart_event != event_key(r['tourney_name'], self.event_policy):
            return None, 'event_name_conflict'
        if chart['surface'] != r['surface']:
            return None, 'surface_conflict'
        order = (0, 1) if r['names'] == (a, b) else (1, 0)
        return {'source_match_id': r['match_id'], 'nominal_date': r['nominal_date'].isoformat(),
                'source_tourney_id': r['tourney_id'],
                'player_1_id': r['player_ids'][order[0]],
                'player_2_id': r['player_ids'][order[1]]}, None


def independent_qualified(metadata, totals, tour_index):
    accepted, rejections = [], []
    for mid in sorted(set(metadata) & set(totals)):
        chart = metadata[mid]
        match, reason = tour_index.resolve(chart)
        if reason:
            rejections.append({'chart_id': mid, 'reason': reason})
            continue
        entry = {**chart, **match}
        for p in (1, 2):
            entry.update({f'p{p}_{key}': value for key, value in zip(DIRECTIONS, totals[mid][p-1])})
        accepted.append(entry)
    # Different composite IDs cannot double-count the same real Tour match.
    reuse = Counter(r['source_match_id'] for r in accepted)
    duplicate_sources = {mid for mid, count in reuse.items() if count > 1}
    good = []
    for entry in accepted:
        if entry['source_match_id'] in duplicate_sources:
            rejections.append({'chart_id': entry['chart_id'], 'reason': 'source_match_reused'})
        else:
            good.append(entry)
    return good, {'rejected_joins': rejections,
                  'metadata_without_total': sorted(set(metadata)-set(totals)),
                  'total_without_metadata': sorted(set(totals)-set(metadata))}


def exclude_postdated_charts(metadata, publication):
    last_day = utc(publication).date()
    bad = sorted(mid for mid, row in metadata.items() if day(row['chart_date']) > last_day)
    bad_set = set(bad)
    return {mid: row for mid, row in metadata.items() if mid not in bad_set}, bad


def independent_assignments(targets, ledger):
    """A target's own cutoff controls its snapshot, including training rows."""
    versions = []
    for entry in ledger:
        publication = max(utc(entry['author_date']), utc(entry['committer_date']))
        versions.append((publication, str(entry['commit_sha'])))
    if len({sha for _, sha in versions}) != len(versions):
        raise ValueError('Repeated snapshot SHA')
    if len({time for time, _ in versions}) != len(versions):
        raise ValueError('Snapshot publication tie needs an explicit source rule')
    versions.sort()
    needed = ('match_id', 'season', 'tourney_date', 'player_a_id', 'player_b_id')
    data = targets.loc[:, list(needed)]
    if data.match_id.duplicated().any() or data.match_id.isna().any():
        raise ValueError('Unique target IDs required')
    result = []
    for r in data.itertuples(index=False):
        date = day(r.tourney_date)
        if (int(r.season) != float(r.season) or not 2009 <= int(r.season) <= 2023
                or date.year > 2023 or not (date.year == int(r.season)
                or (date.year == int(r.season)-1 and date.month == 12))):
            raise ValueError('Only development targets with coherent dates allowed')
        cutoff = datetime.combine(date-timedelta(days=21), datetime.min.time(), timezone.utc)
        candidates = [v for v in versions if v[0] <= cutoff]
        result.append({'match_id': str(r.match_id), 'season': int(r.season),
            'cutoff_utc': cutoff.isoformat(), 'snapshot_sha': candidates[-1][1] if candidates else '',
            'player_a_id': str(r.player_a_id), 'player_b_id': str(r.player_b_id)})
    return pd.DataFrame(result)


def independent_coverage(assignments, charts_by_snapshot):
    prefix = {}
    for sha, charts in charts_by_snapshot.items():
        appearances = defaultdict(list)
        for chart in charts:
            for p in (1, 2):
                appearances[chart[f'player_{p}_id']].append((day(chart['chart_date']),
                    sum(chart[f'p{p}_{key}'] for key in DIRECTIONS)))
        for pid, values in appearances.items():
            values.sort()
            counts, cumulative = [], [0]
            for date, count in values:
                counts.append(date)
                cumulative.append(cumulative[-1]+count)
            prefix[(sha, pid)] = counts, cumulative
    rows = []
    for r in assignments.itertuples(index=False):
        cutoff = utc(r.cutoff_utc).date()
        item = {'match_id': r.match_id, 'snapshot_sha': r.snapshot_sha, 'cutoff_utc': r.cutoff_utc}
        for side in ('a', 'b'):
            dates, cumulative = prefix.get((r.snapshot_sha, str(getattr(r, f'player_{side}_id'))), ([], [0]))
            count = bisect_right(dates, cutoff)
            item[f'chart_count_{side}'] = count
            item[f'direction_opportunities_{side}'] = cumulative[count]
            item[f'latest_chart_date_{side}'] = dates[count-1].isoformat() if count else ''
        rows.append(item)
    return pd.DataFrame(rows)


def _path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT/p


def audit_manifest(manifest_path, inventory_path, targets_path, output_path):
    """Manifest adapter is intentionally small; no network or data acquisition."""
    manifest = json.loads(Path(manifest_path).read_text())
    snapshots = manifest['snapshots']
    event_binding = manifest['event_identity_policy']
    if (_path(event_binding['path']).resolve() != EVENT_POLICY_PATH.resolve()
            or event_binding['sha256'] != sha256(EVENT_POLICY_PATH)):
        raise ValueError('Producer and independent event policies differ')
    for path, digest in manifest['input_sha256'].items():
        if sha256(_path(path)) != digest:
            raise ValueError('Pinned inventory/target bytes changed')
    # Independently derive the complete metadata-path ledger, rather than
    # treating the producer's selected snapshots as the candidate universe.
    api = manifest['metadata_history_api']
    if sha256(_path(api['path'])) != api['sha256']:
        raise ValueError('Metadata-path commit ledger changed')
    raw_commits = json.loads(_path(api['path']).read_text())
    if not isinstance(raw_commits, list) or len(raw_commits) >= 100:
        raise ValueError('Commit ledger pagination not certified')
    expected_ledger = []
    for item in raw_commits:
        author, committer = utc(item['commit']['author']['date']), utc(item['commit']['committer']['date'])
        available = max(author, committer)
        if available.year <= 2023 and available <= utc(manifest['maximum_cutoff_utc']):
            expected_ledger.append((available, item['sha'], author, committer))
    actual_ledger = [(max(utc(s['author_date']), utc(s['committer_date'])), s['commit_sha'],
                      utc(s['author_date']), utc(s['committer_date'])) for s in snapshots]
    if sorted(expected_ledger) != sorted(actual_ledger):
        raise ValueError('Snapshot ledger is not the pinned metadata-path history')
    tour = IndependentTourIndex(load_tour_metadata(inventory_path))
    charts, diagnostics = {}, {}
    for entry in snapshots:
        sha = entry['commit_sha']
        publication = max(utc(entry['author_date']), utc(entry['committer_date']))
        if publication.year > 2023:
            raise ValueError('Final-year source snapshot prohibited')
        if utc(entry['snapshot_available_utc']) != publication:
            raise ValueError('Snapshot availability differs from both declared Git dates')
        payloads = {}
        for kind in ('metadata', 'serve_direction'):
            source = entry[kind]
            if source.get('status') == 'missing_at_snapshot':
                payloads[kind] = None
                continue
            path = _path(source['path'])
            if sha256(path) != source['sha256']:
                raise ValueError('Pinned source bytes changed')
            if f'/{sha}/' not in source['url']:
                raise ValueError('Source URL must bind the same commit')
            payloads[kind] = path.read_bytes()
        meta, md = independent_metadata(payloads['metadata']) if payloads['metadata'] is not None else ({}, {'status': 'missing_at_snapshot'})
        meta, postdated = exclude_postdated_charts(meta, publication.isoformat())
        md['postdated_chart_ids'] = postdated
        totals, sd = independent_totals(payloads['serve_direction']) if payloads['serve_direction'] is not None else ({}, {'status': 'missing_at_snapshot'})
        qualified, qd = independent_qualified(meta, totals, tour)
        charts[sha] = qualified
        diagnostics[sha] = {'metadata': md, 'aggregate': sd, 'join': qd,
                            'qualified_charts': len(qualified)}
    target_columns = ['match_id', 'season', 'tourney_date', 'player_a_id', 'player_b_id']
    targets = pd.read_csv(targets_path, usecols=target_columns,
                          dtype={'player_a_id': str, 'player_b_id': str})
    if len(targets) != manifest['target_rows']:
        raise ValueError('Manifest target population differs')
    assignment = independent_assignments(targets, snapshots)
    if utc(assignment.cutoff_utc.max()) != utc(manifest['maximum_cutoff_utc']):
        raise ValueError('Largest permitted source cutoff changed')
    coverage = independent_coverage(assignment, charts)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(out.with_name('independent_target_coverage.csv'), index=False)
    # Compare every admitted source side/count and every original target, not
    # only totals. Production helpers are never called by this audit.
    directory = Path(manifest_path).parent
    expected_rows = []
    availability = {s['commit_sha']: utc(s['snapshot_available_utc']).isoformat() for s in snapshots}
    for sha, rows in charts.items():
        for r in rows:
            for p in (1, 2):
                expected_rows.append({'snapshot_sha': sha, 'snapshot_available_utc': availability[sha],
                    'chart_id': r['chart_id'], 'chart_date': r['chart_date'],
                    'source_match_id': r['source_match_id'], 'source_tourney_id': r['source_tourney_id'],
                    'source_nominal_date': r['nominal_date'], 'surface': r['surface'], 'round': r['round'],
                    'player_side': str(p), 'player_id': r[f'player_{p}_id'],
                    'opponent_id': r[f'player_{3-p}_id'],
                    **{k: str(r[f'p{p}_{k}']) for k in DIRECTIONS}})
    expected = pd.DataFrame(expected_rows)
    observed = pd.read_csv(directory/'qualified_charts.csv.gz', dtype=str, keep_default_na=False)
    observed['snapshot_available_utc'] = observed.snapshot_available_utc.map(lambda v: utc(v).isoformat())
    keys = ['snapshot_sha', 'chart_id', 'player_side']
    expected = expected.sort_values(keys).reset_index(drop=True)
    observed = observed.sort_values(keys).reset_index(drop=True)
    if len(expected) != len(observed):
        mismatch = set(map(tuple, expected[keys].to_numpy())) ^ set(map(tuple, observed[keys].to_numpy()))
        raise ValueError(f'Qualified chart count differs; first keys: {sorted(mismatch)[:8]}')
    for column in expected:
        if not expected[column].astype(str).equals(observed[column].astype(str)):
            raise ValueError(f'Independent qualified chart values differ in {column}')
    actual_coverage = pd.read_csv(directory/'target_snapshot_coverage.csv', dtype=str, keep_default_na=False)
    if actual_coverage.match_id.tolist() != targets.match_id.astype(str).tolist():
        raise ValueError('Coverage target order/cohort changed')
    if actual_coverage.target_index.astype(int).tolist() != list(range(len(targets))):
        raise ValueError('Coverage source row index changed')
    actual_coverage.cutoff_utc = actual_coverage.cutoff_utc.map(lambda v: utc(v).isoformat())
    for column in coverage:
        if coverage[column].astype(str).tolist() != actual_coverage[column].tolist():
            raise ValueError(f'Independent coverage differs in {column}')
    for sha, text in zip(actual_coverage.snapshot_sha, actual_coverage.snapshot_available_utc):
        if (utc(text).isoformat() if text else '') != availability.get(sha, ''):
            raise ValueError('Target snapshot availability changed')
    qualification_path = directory/'source_qualification.json'
    qualification = json.loads(qualification_path.read_text())
    for path, digest in qualification['artifact_sha256'].items():
        if sha256(_path(path)) != digest:
            raise ValueError('Source qualification artifact hash changed')
    if qualification['source_manifest_sha256'] != sha256(manifest_path):
        raise ValueError('Qualification used another manifest')
    if qualification['source_code_sha256'] != sha256(ROOT/'scripts/mcp_source_round14.py'):
        raise ValueError('Qualification source code changed')
    if qualification['event_identity_policy']['sha256'] != sha256(EVENT_POLICY_PATH):
        raise ValueError('Qualification used another event policy')
    by_year = {}
    for year in sorted(targets.season.unique()):
        group = coverage.loc[targets.season.eq(year)]
        by_year[str(year)] = {'target_rows': len(group),
            'with_snapshot': int(group.snapshot_sha.ne('').sum()),
            'both_players_have_chart': int((group.chart_count_a.gt(0) & group.chart_count_b.gt(0)).sum()),
            'either_player_has_chart': int((group.chart_count_a.gt(0) | group.chart_count_b.gt(0)).sum()),
            'both_players_have_direction_opportunities': int((group.direction_opportunities_a.gt(0) & group.direction_opportunities_b.gt(0)).sum())}
    if by_year != qualification['coverage_by_year']:
        raise ValueError('Published annual coverage summary differs')
    semantic_path = directory/'semantic_audit.json'
    semantic = json.loads(semantic_path.read_text())
    semantic_counts = [{k: v for k, v in result.items() if k != 'mismatches'}
                       for result in semantic['full_snapshot_diagnostic']['comparisons']]
    # The diagnostic mismatch IDs are deliberately never used by this parser,
    # identity join or coverage reconstruction, especially in earlier versions.
    result = {'status': 'passed_source_mechanics_only',
              'source_manifest_sha256': sha256(manifest_path),
              'inventory_sha256': sha256(inventory_path), 'targets_sha256': sha256(targets_path),
              'audit_source_sha256': sha256(__file__), 'model_fits': 0,
              'audit_tests_sha256': sha256(ROOT/'tests/test_mcp_source_audit_round14.py'),
              'producer_source_sha256': qualification['source_code_sha256'],
              'event_policy_path': str(EVENT_POLICY_PATH.relative_to(ROOT)),
              'event_policy_sha256': sha256(EVENT_POLICY_PATH),
              'outcome_columns_requested': [], 'final_year_raw_opened': False,
              'publication_tier': 'assumed public by max(author,committer), not archival proof',
              'target_rows': len(targets), 'snapshots': diagnostics,
              'coverage_by_year': by_year,
              'coverage_rows': len(coverage),
              'qualified_player_rows': len(expected), 'qualified_value_max_error': 0,
              'coverage_value_max_error': 0, 'source_match_reuse_policy': 'quarantine all aliases in each snapshot',
              'admissible_for_coordinator_authorized_conditional_measurement_pilot': True,
              'model_fitting_readiness': 'Separate feature/learner/protocol checks still required.',
              'semantic_review_binding': {'path': str(semantic_path.relative_to(ROOT)),
                  'sha256': sha256(semantic_path), 'counts_read_from_separate_review': semantic_counts,
                  'exact_point_reconstruction_certified': False,
                  'point_reconstruction_independently_repeated_by_this_script': False,
                  'provider_counts_changed': False, 'later_mismatch_id_blacklist_applied': False,
                  'condition': 'Use original published Total counters with the separately reported semantic discrepancies; no claim of perfect point-level reconstruction.'},
              'limit': 'Source mechanics independently reproduced. Git public availability is assumed, and published direction counters have known semantic reconstruction discrepancies. No model or 2023 prediction was scored.'}
    out.write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT/'results/round14/source_manifest.json')
    parser.add_argument('--inventory', type=Path, default=ROOT/'data/processed/mens_singles_2006_2025.csv')
    parser.add_argument('--targets', type=Path, default=ROOT/'results/round3/development_targets.csv')
    parser.add_argument('--output', type=Path, default=ROOT/'results/round14/source_artifact_audit.json')
    args = parser.parse_args()
    result = audit_manifest(args.manifest, args.inventory, args.targets, args.output)
    print(json.dumps({'status': result['status'], 'targets': result['target_rows']}))


if __name__ == '__main__':
    main()
