"""Pinned, outcome-blind MCP ServeDirection qualification; never fits a model.

Public availability is CONDITIONAL on max(author, committer) Git time. Each
query chooses its own T-21 snapshot; no later corrections are backfilled.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import concurrent.futures
import csv
import datetime as dt
import hashlib
import io
import json
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/raw/mcp_round14'
OUTPUT = ROOT / 'results/round14'
EVENT_RULES_PATH = ROOT / 'data/manual/mcp_event_aliases_round14.json'
REPOSITORY = 'JeffSackmann/tennis_MatchChartingProject'
DIRECTIONS = ('deuce_wide', 'deuce_middle', 'deuce_t', 'ad_wide', 'ad_middle', 'ad_t')
ERRORS = ('err_net', 'err_wide', 'err_deep', 'err_wide_deep', 'err_foot', 'err_unknown')
META_HEADER = ('match_id', 'Player 1', 'Player 2', 'Pl 1 hand', 'Pl 2 hand', 'Gender',
               'Date', 'Tournament', 'Round', 'Time', 'Court', 'Surface', 'Umpire',
               'Best of', 'Final TB?', 'Charted by')
AGG_HEADER = ('match_id', 'row') + DIRECTIONS + ERRORS
KEY_FIELDS = ('match_id', 'Player 1', 'Player 2', 'Gender', 'Date', 'Round', 'Surface', 'Tournament')
ROUNDS = frozenset(('R128', 'R64', 'R32', 'R16', 'QF', 'SF', 'F', 'RR'))
SURFACES = frozenset(('Hard', 'Clay', 'Grass', 'Carpet'))
INVENTORY_COLUMNS = ('source', 'season', 'match_id', 'tourney_id', 'tourney_name', 'tourney_date',
                     'round', 'surface', 'player_a_id', 'player_b_id',
                     'player_a_name', 'player_b_name')
TARGET_COLUMNS = ('match_id', 'season', 'tourney_date', 'player_a_id', 'player_b_id')
LONG_COLUMNS = ('snapshot_sha', 'snapshot_available_utc', 'chart_id', 'chart_date',
                'source_match_id', 'source_tourney_id', 'source_nominal_date',
                'surface', 'round', 'player_side', 'player_id', 'opponent_id') + DIRECTIONS


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def utc(value):
    result = pd.Timestamp(value)
    return result.tz_localize('UTC') if result.tzinfo is None else result.tz_convert('UTC')


def utc_text(value):
    return utc(value).isoformat().replace('+00:00', 'Z')


def day(value):
    s = str(value)
    result = pd.to_datetime(s, format='%Y%m%d') if re.fullmatch(r'\d{8}', s) else pd.Timestamp(s)
    if result.tzinfo is not None or result != result.normalize():
        raise ValueError('Expected timezone-free nominal calendar day')
    return result


def name_key(value):
    """Exact casefold + outer whitespace; no accents, aliases or fuzzy repair."""
    s = str(value).strip()
    if not s or not s.isascii():
        raise ValueError('Missing or non-ASCII identity key')
    return s.casefold()


def load_inventory_metadata(path):
    # No outcome/score column is ever passed to pandas, even in the first pass.
    first = pd.read_csv(path, usecols=['source', 'season'])
    eligible = first.source.eq('tour') & pd.to_numeric(first.season).between(2006, 2023)
    data = pd.read_csv(path, usecols=list(INVENTORY_COLUMNS), dtype=str,
                       keep_default_na=False, skiprows=lambda n: n > 0 and not eligible.iloc[n - 1])
    if len(data) != int(eligible.sum()):
        raise ValueError('Inventory metadata two-pass row mismatch')
    data.attrs['input_sha256'] = sha256(Path(path).read_bytes())
    return data


def load_target_metadata(path):
    data = pd.read_csv(path, usecols=list(TARGET_COLUMNS), dtype=str, keep_default_na=False)
    validate_targets(data)
    return data


def validate_targets(targets):
    if not set(TARGET_COLUMNS).issubset(targets) or targets.columns.duplicated().any():
        raise ValueError('Target metadata schema')
    if targets.match_id.duplicated().any() or not targets.index.is_unique:
        raise ValueError('Duplicate target identity or index')
    for row in targets.to_dict('records'):
        if int(row['season']) not in range(2009, 2024):
            raise ValueError('Development target season must be 2009..2023')
        d = day(row['tourney_date'])
        if d.year not in (int(row['season']) - 1, int(row['season'])) or d.year > 2023:
            raise ValueError('Target actual date outside development season')
        if d.year < int(row['season']) and not (d.month == 12 and d.day >= 25):
            raise ValueError('Unexpected prior-year season date')
        if not row['player_a_id'] or not row['player_b_id'] or row['player_a_id'] == row['player_b_id']:
            raise ValueError('Target player identity')


def canonical_ledger(commits):
    result = []
    seen = set()
    for c in commits:
        raw = c.get('commit', c)
        author = raw.get('author_date') or raw.get('author', {}).get('date')
        committer = raw.get('committer_date') or raw.get('committer', {}).get('date')
        s = c.get('sha') or c.get('commit_sha') or c.get('snapshot_sha')
        if not isinstance(s, str) or not re.fullmatch('[0-9a-f]{40}', s) or not author or not committer:
            raise ValueError('Incomplete commit provenance')
        if s in seen:
            raise ValueError('Duplicate commit SHA')
        seen.add(s)
        available = max(utc(author), utc(committer))
        if available.year > 2023:
            continue
        result.append({'snapshot_sha': s, 'commit_sha': s, 'author_date': utc_text(author),
                       'committer_date': utc_text(committer), 'snapshot_available_utc': utc_text(available),
                       'commit_url': f'https://github.com/{REPOSITORY}/commit/{s}'})
    result.sort(key=lambda x: (x['snapshot_available_utc'], x['snapshot_sha']))
    if len({r['snapshot_available_utc'] for r in result}) != len(result):
        raise ValueError('Ambiguous same-availability commits: require declared tie policy')
    return result


def select_snapshots(targets, snapshots):
    validate_targets(targets)
    items = canonical_ledger(snapshots)
    times = [utc(x['snapshot_available_utc']) for x in items]
    records = []
    for position, row in enumerate(targets.to_dict('records')):
        cutoff = utc(day(row['tourney_date']) - pd.Timedelta(days=21))
        index = bisect.bisect_right(times, cutoff) - 1
        selected = items[index] if index >= 0 else None
        records.append({'target_index': position, 'match_id': row['match_id'],
                        'cutoff_utc': utc_text(cutoff),
                        'snapshot_sha': selected['snapshot_sha'] if selected else '',
                        'snapshot_available_utc': selected['snapshot_available_utc'] if selected else ''})
    return pd.DataFrame(records, index=targets.index)


def _strict_quote_lexing(line):
    # csv.reader(strict=True) alone accepts quotes embedded in unquoted fields.
    state = 'start'
    i = 0
    while i < len(line):
        char = line[i]
        if state == 'start':
            if char == '"':
                state = 'quoted'
            elif char != ',':
                state = 'plain'
        elif state == 'plain':
            if char == '"':
                raise csv.Error('Quote inside an unquoted field')
            if char == ',':
                state = 'start'
        elif state == 'quoted':
            if char == '"':
                if i + 1 < len(line) and line[i + 1] == '"':
                    i += 1
                else:
                    state = 'closed'
        elif state == 'closed':
            if char != ',':
                raise csv.Error('Trailing characters after quoted field')
            state = 'start'
        i += 1
    if state == 'quoted':
        raise csv.Error('Unclosed quoted field')


def _physical_rows(payload, expected_header):
    # Latin1 preserves each original byte; semantic identity keys must be ASCII.
    lines = payload.decode('latin1').splitlines()
    if not lines:
        raise ValueError('Empty source file')
    header = next(csv.reader([lines[0]], strict=True))
    if tuple(header) != expected_header:
        raise ValueError('Unexpected source header')
    for number, line in enumerate(lines[1:], 2):
        source_id = line.split(',', 1)[0]
        try:
            _strict_quote_lexing(line)
            row = next(csv.reader([line], strict=True))
            yield number, source_id, row, None
        except csv.Error:
            yield number, source_id, None, 'malformed_csv'


def _diagnostics():
    return {'quarantine': [], 'exact_duplicates': [], 'empty_padding_rows': [],
            'nonkey_metadata_variations': [], 'physical_rows': 0}


def parse_metadata(payload):
    rows = {}
    bad = set()
    diag = _diagnostics()
    for number, source_id, row, error in _physical_rows(payload, META_HEADER):
        diag['physical_rows'] += 1
        if error is None and len(row) != len(META_HEADER):
            error = 'metadata_column_count'
        record = dict(zip(META_HEADER, row)) if error is None else None
        if error is None:
            try:
                if any(not record[k].isascii() for k in KEY_FIELDS):
                    raise ValueError('non_ascii_identity_key')
                p1, p2 = name_key(record['Player 1']), name_key(record['Player 2'])
                if p1 == p2 or record['Gender'] != 'M':
                    raise ValueError('invalid_players_or_gender')
                if record['Round'] not in ROUNDS or record['Surface'] not in SURFACES:
                    raise ValueError('unsupported_round_or_surface')
                if not re.fullmatch(r'\d{8}', record['Date']):
                    raise ValueError('invalid_chart_date')
                chart_day = day(record['Date'])
                if chart_day.year > 2023:
                    raise ValueError('sealed_year_chart')
                prefix = record['Date'] + '-M-'
                suffix = '-' + p1.replace(' ', '_') + '-' + p2.replace(' ', '_')
                if not source_id.startswith(prefix) or not source_id.casefold().endswith(suffix):
                    raise ValueError('composite_id_name_or_date_conflict')
                if not source_id.casefold().endswith(('-' + record['Round'] + suffix).casefold()):
                    raise ValueError('composite_id_round_conflict')
                record.update(chart_id=source_id, chart_date=chart_day.strftime('%Y-%m-%d'),
                              name_1=p1, name_2=p2, line_number=number)
            except ValueError as exc:
                error = str(exc)
        if error:
            bad.add(source_id);diag['quarantine'].append({'chart_id': source_id, 'line': number, 'reason': error})
            continue
        if source_id in rows:
            prior = rows[source_id]
            if any(record[k] != prior[k] for k in KEY_FIELDS):
                bad.add(source_id);diag['quarantine'].append({'chart_id': source_id, 'line': number, 'reason': 'conflicting_metadata'})
            elif all(record[k] == prior[k] for k in META_HEADER):
                diag['exact_duplicates'].append({'chart_id': source_id, 'line': number, 'kept_line': prior['line_number']})
            else:
                diag['nonkey_metadata_variations'].append({'chart_id': source_id, 'line': number,
                                                          'kept_line': prior['line_number']})
        else:
            rows[source_id] = record
    rows = {k: v for k, v in rows.items() if k not in bad}
    diag['qualified_metadata_ids'] = len(rows)
    diag['quarantined_ids'] = sorted(bad)
    return rows, diag


def parse_serve_direction(payload):
    rows = {};bad = set();diag = _diagnostics()
    codes = {f'{p} {r}' for p in (1, 2) for r in ('Total', '1', '2')}
    for number, source_id, row, error in _physical_rows(payload, AGG_HEADER):
        diag['physical_rows'] += 1
        if error is None and len(row) > len(AGG_HEADER):
            if all(x == '' for x in row[len(AGG_HEADER):]):
                diag['empty_padding_rows'].append(number);row = row[:len(AGG_HEADER)]
            else:
                error = 'nonempty_overflow'
        if error is None and len(row) != len(AGG_HEADER):
            error = 'aggregate_column_count'
        if error is None and (not source_id or not source_id.isascii() or row[1] not in codes):
            error = 'invalid_aggregate_key'
        if error is None and any(not re.fullmatch(r'\d+', x) for x in row[2:]):
            error = 'noninteger_or_negative_count'
        if error:
            bad.add(source_id);diag['quarantine'].append({'chart_id': source_id, 'line': number, 'reason': error});continue
        values = tuple(int(x) for x in row[2:]);key = (source_id, row[1])
        if key in rows:
            prior, oldline = rows[key]
            if values != prior:
                bad.add(source_id);diag['quarantine'].append({'chart_id': source_id, 'line': number, 'reason': 'conflicting_aggregate_row', 'row': row[1]})
            else:
                diag['exact_duplicates'].append({'chart_id': source_id, 'row': row[1], 'line': number, 'kept_line': oldline})
        else:
            rows[key] = values, number
    output = {};checked = 0
    for source_id in sorted({key[0] for key in rows}):
        if source_id in bad:
            continue
        if any((source_id, f'{side} Total') not in rows for side in (1, 2)):
            bad.add(source_id);diag['quarantine'].append({'chart_id': source_id, 'reason': 'missing_side_total'});continue
        for side in (1, 2):
            total = rows[(source_id, f'{side} Total')][0]
            if all((source_id, f'{side} {r}') in rows for r in ('1', '2')):
                first = rows[(source_id, f'{side} 1')][0];second = rows[(source_id, f'{side} 2')][0]
                if any(t != a + b for t, a, b in zip(total, first, second)):
                    bad.add(source_id);diag['quarantine'].append({'chart_id': source_id, 'reason': 'component_total_conflict', 'side': side})
                checked += 1
        if source_id not in bad:
            output[source_id] = {side: dict(zip(DIRECTIONS, rows[(source_id, f'{side} Total')][0][:6])) for side in (1, 2)}
    diag['qualified_aggregate_ids'] = len(output);diag['quarantined_ids'] = sorted(bad)
    diag['component_total_groups_checked'] = checked
    return output, diag


def build_identity_index(inventory):
    if not set(INVENTORY_COLUMNS).issubset(inventory):
        raise ValueError('Inventory metadata schema')
    selected = inventory.loc[inventory.source.eq('tour') & pd.to_numeric(inventory.season).between(2006, 2023), list(INVENTORY_COLUMNS)]
    index = collections.defaultdict(list)
    for row in selected.to_dict('records'):
        date = day(row['tourney_date']);season = int(row['season'])
        if date.year not in (season - 1, season) or date.year > 2023:
            raise ValueError('Inventory date/season conflict')
        if date.year < season and not (date.month == 12 and date.day >= 25):
            raise ValueError('Inventory unexpected prior-year date')
        if not str(row['match_id']).startswith('tour:' + str(row['tourney_id']) + ':'):
            raise ValueError('Inventory source ID namespace')
        try:
            a, b = name_key(row['player_a_name']), name_key(row['player_b_name'])
        except ValueError:
            continue
        if row['round'] not in ROUNDS or row['surface'] not in SURFACES:
            continue
        if a == b or not row['player_a_id'] or not row['player_b_id'] or row['player_a_id'] == row['player_b_id']:
            raise ValueError('Inventory ambiguous player identity')
        row.update(nominal_date=date, name_a=a, name_b=b)
        index[(tuple(sorted((a, b))), row['round'])].append(row)
    return index


def event_key(value, rules):
    expected = ['require_nonempty_ascii', 'strip_and_casefold', 'underscore_and_hyphen_to_space',
                'remove_ascii_apostrophe_and_period', 'collapse_whitespace', 'remove_one_terminal_masters_word']
    if rules.get('normalization') != expected:
        raise ValueError('Unreviewed event normalization policy')
    text = str(value).strip().casefold()
    if not text or not text.isascii():
        return ''
    text = text.replace('_', ' ').replace('-', ' ').replace("'", '').replace('.', '')
    text = ' '.join(text.split())
    if set(text.split()).intersection(rules['blocked_tokens']):
        return ''
    if any((' ' + phrase + ' ') in (' ' + text + ' ') for phrase in rules['blocked_phrases']):
        return ''
    if text.endswith(' masters'):
        text = text[:-8]
    return rules['canonical_aliases'].get(text, text)


def qualify_snapshot(metadata, totals, inventory_index, snapshot, event_rules):
    records = [];quarantine = []
    for chart_id, meta in sorted(metadata.items()):
        if chart_id not in totals:
            quarantine.append({'chart_id': chart_id, 'reason': 'no_qualified_aggregate'});continue
        date = day(meta['chart_date'])
        if date > utc(snapshot['snapshot_available_utc']).tz_localize(None).normalize():
            quarantine.append({'chart_id': chart_id, 'reason': 'postdated_chart'});continue
        candidates = [r for r in inventory_index.get((tuple(sorted((meta['name_1'], meta['name_2']))), meta['Round']), [])
                      if r['nominal_date'] <= date <= r['nominal_date'] + pd.Timedelta(days=20)]
        if len(candidates) != 1:
            quarantine.append({'chart_id': chart_id, 'reason': 'no_identity_candidate' if not candidates else 'ambiguous_identity_candidates',
                               'candidate_source_ids': [r['match_id'] for r in candidates]});continue
        source = candidates[0]
        chart_event = event_key(meta['Tournament'], event_rules)
        source_event = event_key(source['tourney_name'], event_rules)
        if not chart_event or not source_event or chart_event != source_event:
            quarantine.append({'chart_id': chart_id, 'reason': 'event_name_conflict_or_unsupported',
                               'candidate_source_ids': [source['match_id']], 'chart_event': meta['Tournament'],
                               'source_event': source['tourney_name']});continue
        if meta['Surface'] != source['surface']:
            quarantine.append({'chart_id': chart_id, 'reason': 'surface_conflict', 'candidate_source_ids': [source['match_id']]});continue
        p1 = source['player_a_id'] if source['name_a'] == meta['name_1'] else source['player_b_id']
        p2 = source['player_b_id'] if source['name_a'] == meta['name_1'] else source['player_a_id']
        for side, player, opponent in ((1, p1, p2), (2, p2, p1)):
            records.append({'snapshot_sha': snapshot['snapshot_sha'], 'snapshot_available_utc': snapshot['snapshot_available_utc'],
                            'chart_id': chart_id, 'chart_date': meta['chart_date'], 'source_match_id': source['match_id'],
                            'source_tourney_id': source['tourney_id'], 'source_nominal_date': source['nominal_date'].strftime('%Y-%m-%d'),
                            'surface': source['surface'], 'round': source['round'], 'player_side': side,
                            'player_id': player, 'opponent_id': opponent, **totals[chart_id][side]})
    # Multiple chart IDs of one original match are not independently observed matches.
    grouped = collections.defaultdict(set)
    for r in records:
        grouped[r['source_match_id']].add(r['chart_id'])
    collisions = {s: ids for s, ids in grouped.items() if len(ids) > 1}
    if collisions:
        for source, ids in collisions.items():
            quarantine.extend({'chart_id': i, 'reason': 'multiple_chart_ids_for_source_match', 'candidate_source_ids': [source]} for i in ids)
        records = [r for r in records if r['source_match_id'] not in collisions]
    return pd.DataFrame(records, columns=LONG_COLUMNS), {'quarantine': quarantine,
                                                        'qualified_chart_count': len(records) // 2,
                                                        'qualified_player_rows': len(records)}


def build_coverage(targets, plan, charts):
    if not targets.index.equals(plan.index) or not np.array_equal(targets.match_id.to_numpy(), plan.match_id.to_numpy()):
        raise ValueError('Coverage query alignment')
    lookup = {}
    for key, group in charts.groupby(['snapshot_sha', 'player_id'], sort=False):
        group = group.sort_values(['chart_date', 'chart_id'])
        dates = [day(x) for x in group.chart_date]
        opportunities = group[list(DIRECTIONS)].sum(axis=1).to_numpy(dtype=np.int64)
        lookup[key] = dates, np.cumsum(opportunities)
    result = plan.copy()
    for side in ('a', 'b'):
        counts = [];opportunities = [];latest = []
        for row, choice in zip(targets.to_dict('records'), plan.to_dict('records')):
            dates, cum = lookup.get((choice['snapshot_sha'], row[f'player_{side}_id']), ([], []))
            cutoff = utc(choice['cutoff_utc']).tz_localize(None)
            n = bisect.bisect_right(dates, cutoff)
            counts.append(n);opportunities.append(int(cum[n - 1]) if n else 0)
            latest.append(dates[n - 1].strftime('%Y-%m-%d') if n else '')
        result[f'chart_count_{side}'] = counts
        result[f'direction_opportunities_{side}'] = opportunities
        result[f'latest_chart_date_{side}'] = latest
    return result


def _request(url, path, expected_sha=None, missing_ok=False):
    path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        payload = path.read_bytes()
        if expected_sha is not None and sha256(payload) != expected_sha:
            raise ValueError(f'Cached content hash mismatch: {path}')
        return {'path': str(path.relative_to(ROOT)), 'url': url, 'sha256': sha256(payload), 'bytes': len(payload), 'status': 'present'}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'ATP-MCP-source-audit'}), timeout=60) as response:
            payload = response.read()
    except urllib.error.HTTPError as error:
        if error.code == 404 and missing_ok:
            return {'path': str(path.relative_to(ROOT)), 'url': url, 'sha256': None, 'bytes': 0, 'status': 'missing_at_snapshot', 'http_status': 404}
        raise
    if expected_sha is not None and sha256(payload) != expected_sha:
        raise ValueError('Downloaded source hash mismatch')
    path.write_bytes(payload)
    return {'path': str(path.relative_to(ROOT)), 'url': url, 'sha256': sha256(payload), 'bytes': len(payload),
            'status': 'present', 'retrieved_at_utc': dt.datetime.now(dt.timezone.utc).isoformat()}


def _reuse_precheck_cache(cache):
    precheck = ROOT / 'results/round13/mcp_snapshot_feasibility.json'
    if not precheck.exists():
        return
    evidence = json.loads(precheck.read_text())
    for s in evidence['snapshots']:
        entry = s['metadata'];old = Path(entry['cache_path']);dest = cache / s['commit_sha'] / 'charting-m-matches.csv'
        if old.exists() and sha256(old.read_bytes()) == entry['sha256'] and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True);shutil.copyfile(old, dest)
    review = ROOT / 'results/round13/mcp_snapshot_review.json'
    if review.exists():
        r = json.loads(review.read_text());entry = r['aggregate'];old = Path(entry['cache_path'])
        dest = cache / r['commit_sha'] / 'charting-m-stats-ServeDirection.csv'
        if old.exists() and sha256(old.read_bytes()) == entry['sha256'] and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True);shutil.copyfile(old, dest)


def prepare_manifest(targets, target_path, inventory_path, cache, output):
    output.mkdir(parents=True, exist_ok=True);manifest_path = output / 'source_manifest.json'
    maximum = max(day(x) for x in targets.tourney_date) - pd.Timedelta(days=21)
    if maximum.year > 2023:
        raise ValueError('Refuse final-year source request')
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        policy = manifest.get('event_identity_policy')
        if policy is not None and sha256((ROOT / policy['path']).read_bytes()) != policy['sha256']:
            raise ValueError('Pinned event identity policy changed')
        if manifest['maximum_cutoff_utc'] != utc_text(maximum):
            raise ValueError('Frozen manifest target range changed')
        for path, digest in manifest['input_sha256'].items():
            if sha256((ROOT / path).read_bytes()) != digest:
                raise ValueError('Frozen input hash mismatch')
        for snapshot in manifest['snapshots']:
            for field in ('metadata', 'serve_direction'):
                item = snapshot[field]
                if item['status'] == 'present':
                    _request(item['url'], ROOT / item['path'], expected_sha=item['sha256'])
        return manifest
    _reuse_precheck_cache(cache)
    api_url = f'https://api.github.com/repos/{REPOSITORY}/commits?' + urllib.parse.urlencode({'path': 'charting-m-matches.csv', 'until': utc_text(maximum), 'per_page': 100})
    api = _request(api_url, cache / 'metadata_path_commits.json')
    commits = json.loads((ROOT / api['path']).read_text())
    if not isinstance(commits, list) or len(commits) >= 100:
        raise ValueError('Metadata history requires explicit pagination review')
    ledger = canonical_ledger(commits)
    ledger = [r for r in ledger if utc(r['snapshot_available_utc']) <= utc(maximum)]
    plan = select_snapshots(targets, ledger);used = set(plan.snapshot_sha) - {''}
    # Retain every commit in the manifest so root can independently select as of.
    def download(s):
        base = f'https://raw.githubusercontent.com/{REPOSITORY}/{s["snapshot_sha"]}/'
        result = dict(s)
        result['selected_target_count'] = int(plan.snapshot_sha.eq(s['snapshot_sha']).sum())
        result['metadata'] = _request(base + 'charting-m-matches.csv', cache / s['snapshot_sha'] / 'charting-m-matches.csv')
        result['serve_direction'] = _request(base + 'charting-m-stats-ServeDirection.csv', cache / s['snapshot_sha'] / 'charting-m-stats-ServeDirection.csv', missing_ok=True)
        return result
    # All ledger versions are small metadata/one aggregate only; no points or HEAD.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        snapshots = list(pool.map(download, ledger))
    manifest = {'schema_version': 1, 'status': 'content_pinned_source_only', 'repository': REPOSITORY,
                'publication_assumption': 'Git content assumed publicly available at max(author,committer); not independently archived',
                'independent_archive_verified': False, 'snapshot_policy': 'last metadata-path commit available at each target T-21 00:00 UTC; same-commit metadata+ServeDirection; intermediate aggregate-only commits intentionally omitted',
                'maximum_cutoff_utc': utc_text(maximum), 'metadata_history_api': api, 'snapshots': snapshots,
                'target_rows': len(targets), 'snapshots_selected_by_any_target': len(used),
                'input_sha256': {str(Path(target_path).relative_to(ROOT)): sha256(Path(target_path).read_bytes()),
                                 str(Path(inventory_path).relative_to(ROOT)): sha256(Path(inventory_path).read_bytes())},
                'license': 'MCP CC BY-NC-SA 4.0; retain Jeff Sackmann / Tennis Abstract attribution',
                'models_fitted': 0, 'final_2024_2025_raw_opened': False, 'current_HEAD_or_point_files_read': False}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return manifest


def run(target_path=ROOT / 'results/round3/development_targets.csv',
        inventory_path=ROOT / 'data/processed/mens_singles_2006_2025.csv', cache=CACHE, output=OUTPUT):
    target_path = Path(target_path).resolve();inventory_path = Path(inventory_path).resolve()
    cache = Path(cache).resolve();output = Path(output).resolve()
    targets = load_target_metadata(target_path);inventory = load_inventory_metadata(inventory_path)
    manifest = prepare_manifest(targets, target_path, inventory_path, cache, output)
    event_rules = json.loads(EVENT_RULES_PATH.read_text())
    manifest['event_identity_policy'] = {'path': str(EVENT_RULES_PATH.relative_to(ROOT)), 'sha256': sha256(EVENT_RULES_PATH.read_bytes()),
                                         'application': 'confirm only after unique pair/round/0..20d candidate; never disambiguate'}
    (output / 'source_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    index = build_identity_index(inventory);tables = [];details = []
    for s in manifest['snapshots']:
        metadata, md = parse_metadata((ROOT / s['metadata']['path']).read_bytes())
        if s['serve_direction']['status'] == 'present':
            totals, ad = parse_serve_direction((ROOT / s['serve_direction']['path']).read_bytes())
        else:
            totals = {};ad = {'status': 'missing_at_snapshot', 'quarantine': []}
        table, qd = qualify_snapshot(metadata, totals, index, s, event_rules)
        tables.append(table);details.append({'snapshot_sha': s['snapshot_sha'], 'metadata': md, 'aggregate': ad, 'join': qd})
        print(json.dumps({'snapshot': s['snapshot_sha'][:8], 'date': s['snapshot_available_utc'], 'qualified_charts': len(table) // 2}), flush=True)
    charts = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=LONG_COLUMNS)
    plan = select_snapshots(targets, manifest['snapshots']);coverage = build_coverage(targets, plan, charts)
    chart_path = output / 'qualified_charts.csv.gz';coverage_path = output / 'target_snapshot_coverage.csv'
    charts.to_csv(chart_path, index=False, compression={'method': 'gzip', 'mtime': 0})
    coverage.to_csv(coverage_path, index=False)
    years = {}
    for year in sorted(pd.to_numeric(targets.season).unique()):
        part = coverage.loc[pd.to_numeric(targets.season).eq(year)]
        years[str(year)] = {'target_rows': len(part), 'with_snapshot': int(part.snapshot_sha.ne('').sum()),
                            'both_players_have_chart': int((part.chart_count_a.gt(0) & part.chart_count_b.gt(0)).sum()),
                            'either_player_has_chart': int((part.chart_count_a.gt(0) | part.chart_count_b.gt(0)).sum()),
                            'both_players_have_direction_opportunities': int((part.direction_opportunities_a.gt(0) & part.direction_opportunities_b.gt(0)).sum())}
    qualification = {'schema_version': 1, 'status': 'source_structural_identity_qualification_complete_pending_independent_and_semantic_review',
                     'admitted_for_model_input': False, 'models_fitted': 0, 'predictions_scored': 0,
                     'final_2024_2025_raw_opened': False, 'target_rows': len(targets), 'inventory_tour_metadata_rows': len(inventory),
                     'event_identity_policy': manifest['event_identity_policy'],
                     'source_guard_updates_before_any_fit': ['Added event-name confirmation after independent Olympics/Cincinnati false-join counterexample; supersedes initial provisional qualification.', 'Strict CSV quote lexical checks supplement csv.reader(strict=True).'],
                     'snapshot_count': len(manifest['snapshots']), 'qualified_snapshot_chart_pairs': len(charts) // 2,
                     'distinct_qualified_chart_ids': charts.chart_id.nunique(), 'distinct_original_source_matches': charts.source_match_id.nunique(),
                     'coverage_by_year': years, 'snapshots': details,
                     'source_manifest_sha256': sha256((output / 'source_manifest.json').read_bytes()),
                     'source_code_sha256': sha256(Path(__file__).read_bytes()),
                     'artifact_sha256': {str(chart_path.relative_to(ROOT)): sha256(chart_path.read_bytes()),
                                         str(coverage_path.relative_to(ROOT)): sha256(coverage_path.read_bytes())},
                     'limits': ['Conditional Git publication assumption, no independent archive.',
                                'Metadata-path versions can omit intermediate aggregate-only changes.',
                                'Exact ASCII player names/pair/round and 0..20d uniqueness, then fixed event-name and surface confirmation; no future roster, player alias or outcome disambiguation.',
                                'Total six-direction counts describe the final recorded serve per point (including known second-serve double-fault direction), not all attempts or only serves in play; no error/component columns become inputs.',
                                'All-source history coverage is descriptive, not model performance. Missing targets are retained.']}
    (output / 'source_qualification.json').write_text(json.dumps(qualification, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'rows': len(targets), 'snapshot_charts': len(charts) // 2, 'coverage_2023': years.get('2023')}), flush=True)
    return qualification


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=CACHE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(cache=args.cache_dir, output=args.output)
