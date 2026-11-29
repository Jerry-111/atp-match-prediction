"""Independent raw-score, permutation and scalar-feature audit for Round 15.

This module does not import the production score parser, source loader or feature
builder. It reads only pinned 2006--2023 Tour files, filters inventory identities
before reading outcome-bearing fields, and enumerates the prefix-permutation
expectation rather than using the production closed-form expression.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import datetime as dt
from functools import lru_cache
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/round15'
QUERY_COLUMNS = ('match_id', 'season', 'tourney_date', 'player_a_id', 'player_b_id')
INVENTORY_COLUMNS = ('source', 'season', 'match_id', 'tourney_id', 'tourney_date',
                     'round', 'surface', 'player_a_id', 'player_b_id', 'a_won')
NUMERIC = ('best_of', 'n_sets', 'parsed', 'sets_won', 'match_won', 'prev_win',
           'prev_loss', 'actual_ww', 'actual_lw', 'expected_ww', 'expected_lw',
           'pseudo_ww', 'pseudo_lw', 'variable_prefix', 'pseudo_changed')
RECORD_COLUMNS = ('date', 'source_id', 'surface', 'player_id', 'opponent_id',
                  *NUMERIC, 'set_sequence', 'pseudo_set_sequence', 'games_json',
                  'pseudo_games_json', 'terminal_games_json',
                  'prefix_permutation_json', 'parse_error')
CATEGORIES = ((3, 2), (3, 3), (5, 3), (5, 4), (5, 5))
CONTROL_COLUMNS = tuple(f'setorder_bo{bo}_{n}_{outcome}_log_diff'
                        for bo, n in CATEGORIES for outcome in ('win', 'loss')) + (
    'setorder_unparsed_log_diff', 'setorder_parsed_log_diff', 'setorder_set_rate_diff',
    'setorder_match_rate_diff', 'setorder_expected_after_win_diff',
    'setorder_expected_after_loss_diff', 'setorder_prev_win_log_diff',
    'setorder_prev_loss_log_diff')
REAL_COLUMNS = ('setorder_real_after_win_diff', 'setorder_real_after_loss_diff')
PSEUDO_COLUMNS = ('setorder_pseudo_after_win_diff', 'setorder_pseudo_after_loss_diff')
FEATURE_NAMES = CONTROL_COLUMNS + REAL_COLUMNS + PSEUDO_COLUMNS
WINDOW_DAYS = 1460
HALF_LIFE_DAYS = 728.0
TOLERANCE = 1e-10


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calendar_day(value):
    text = str(value)
    if len(text) == 8 and text.isascii() and text.isdecimal():
        return dt.datetime.strptime(text, '%Y%m%d').date()
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is not None or stamp != stamp.normalize():
        raise ValueError('A calendar date without timezone is required')
    return stamp.date()


def check_season(day, season):
    if day.year != season and not (day.year == season - 1 and day.month == 12 and day.day >= 25):
        raise ValueError('Season/date disagreement')


def independent_queries(targets):
    if (not isinstance(targets, pd.DataFrame) or targets.empty or 'a_won' in targets
            or not targets.index.is_unique or targets.columns.duplicated().any()
            or not set(QUERY_COLUMNS).issubset(targets)):
        raise ValueError('Unique label-free query metadata required')
    seen = set(); result = []
    for row in targets.loc[:, QUERY_COLUMNS].to_dict('records'):
        season = int(row['season']); day = calendar_day(row['tourney_date'])
        if season not in range(2009, 2024):
            raise ValueError('Query outside development seasons')
        check_season(day, season)
        ids = [row[k] for k in ('match_id', 'player_a_id', 'player_b_id')]
        if any(pd.isna(x) or str(x).strip() in ('', 'nan', 'None') for x in ids):
            raise ValueError('Missing query identity')
        identity, a, b = map(str, ids)
        if identity in seen or a == b:
            raise ValueError('Repeated query or self-match')
        seen.add(identity)
        result.append((identity, a, b, day - dt.timedelta(days=21)))
    return result


def literal_complete_sets(score, best_of):
    """Independent literal grammar and first-stopping-time validation."""
    if str(best_of).strip() not in ('3', '5', '3.0', '5.0'):
        raise ValueError('unsupported_best_of')
    bo = int(float(best_of)); pieces = str(score).strip().split(); games = []
    if not pieces:
        raise ValueError('unsupported_score_syntax')
    for piece in pieces:
        annotation = None
        if '(' in piece or ')' in piece:
            if piece.count('(') != 1 or piece.count(')') != 1 or not piece.endswith(')'):
                raise ValueError('unsupported_score_syntax')
            piece, annotation = piece[:-1].split('(')
            if not annotation or not annotation.isascii() or not annotation.isdecimal():
                raise ValueError('unsupported_score_syntax')
        sides = piece.split('-')
        if len(sides) != 2 or any(not x or not x.isascii() or not x.isdecimal() for x in sides):
            raise ValueError('unsupported_score_syntax')
        a, b = map(int, sides)
        if annotation is not None and sorted((a, b)) not in ([6, 7], [12, 13]):
            raise ValueError('annotation_on_non_tiebreak_score')
        high, low = max(a, b), min(a, b)
        valid = ((high == 6 and low <= 4) or (high == 7 and low in (5, 6))
                 or (high >= 8 and high - low == 2) or (high == 13 and low == 12))
        if not valid:
            raise ValueError('unsupported_or_incomplete_score')
        games.append((a, b))
    needed = (bo + 1) // 2; wins = losses = 0
    if len(games) > bo:
        raise ValueError('unsupported_or_incomplete_score')
    for i, (a, b) in enumerate(games):
        wins += int(a > b); losses += int(a < b)
        if (wins >= needed or losses >= needed) and i != len(games) - 1:
            raise ValueError('unsupported_or_incomplete_score')
    if wins != needed or losses >= needed or games[-1][0] < games[-1][1]:
        raise ValueError('unsupported_or_incomplete_score')
    return bo, tuple(games), tuple(int(a > b) for a, b in games)


def independent_permutation(source_id, n):
    if n < 2:
        raise ValueError('Completed ordinary match requires at least two sets')
    hashes = [(hashlib.sha256(('set-order-v1|158|' + str(source_id) + '|' + str(i)).encode('utf-8')).digest(), i)
              for i in range(n - 1)]
    return tuple(i for _, i in sorted(hashes))


def _transition_values(sequence):
    ww = lw = 0
    for first, second in zip(sequence[:-1], sequence[1:]):
        if second:
            if first:
                ww += 1
            else:
                lw += 1
    return ww, lw


@lru_cache(maxsize=None)
def enumerated_counts(sequence):
    """Enumerate position permutations, including identity and repeated outcomes."""
    sequence = tuple(sequence)
    if len(sequence) < 2 or any(x not in (0, 1) for x in sequence):
        raise ValueError('Binary completed path required')
    permutations = itertools.permutations(sequence[:-1])
    possible = [_transition_values(prefix + sequence[-1:]) for prefix in permutations]
    actual = _transition_values(sequence)
    return {'prev_win': sum(sequence[:-1]), 'prev_loss': len(sequence) - 1 - sum(sequence[:-1]),
            'actual_ww': actual[0], 'actual_lw': actual[1],
            'expected_ww': math.fsum(x[0] for x in possible) / len(possible),
            'expected_lw': math.fsum(x[1] for x in possible) / len(possible)}


def independent_pair(date, key, surface, winner, loser, bo, games, sequence, error=''):
    result = []; permutation = independent_permutation(key, len(sequence)) if not error else ()
    for player, opponent, won in ((winner, loser, 1), (loser, winner, 0)):
        if not error:
            own_games = games if won else tuple((b, a) for a, b in games)
            own = tuple(int(a > b) for a, b in own_games)
            pseudo_games = tuple(own_games[i] for i in permutation) + own_games[-1:]
            pseudo = tuple(int(a > b) for a, b in pseudo_games)
            count = enumerated_counts(own); pseudo_count = _transition_values(pseudo)
            values = dict(best_of=bo, n_sets=len(own), parsed=1, sets_won=sum(own),
                          match_won=won, **count, pseudo_ww=pseudo_count[0], pseudo_lw=pseudo_count[1],
                          variable_prefix=int(len(set(own[:-1])) > 1), pseudo_changed=int(own != pseudo))
        else:
            own_games = pseudo_games = own = pseudo = ()
            values = dict.fromkeys(NUMERIC, 0); values.update(best_of=bo, match_won=won)
        result.append(dict(date=calendar_day(date).isoformat(), source_id=key, surface=surface,
                           player_id=player, opponent_id=opponent, **values,
                           set_sequence=''.join('W' if v else 'L' for v in own),
                           pseudo_set_sequence=''.join('W' if v else 'L' for v in pseudo),
                           games_json=json.dumps(own_games), pseudo_games_json=json.dumps(pseudo_games),
                           terminal_games_json=json.dumps(own_games[-1] if own_games else []),
                           prefix_permutation_json=json.dumps(permutation), parse_error=error))
    return result


def independent_history(targets, inventory, raw_rows):
    """Rebuild source rows from raw records; reject identity or label conflicts."""
    maximum = max(row[3] for row in independent_queries(targets))
    if not set(INVENTORY_COLUMNS).issubset(inventory):
        raise ValueError('Inventory schema')
    expected = {}
    # Inspect metadata before accessing the historical winner field.
    mask = inventory.source.eq('tour') & pd.to_numeric(inventory.season, errors='coerce').isin(range(2006, 2024))
    for index, meta in inventory.loc[mask, ['season', 'tourney_date']].iterrows():
        day = calendar_day(meta.tourney_date); check_season(day, int(meta.season))
        if day > maximum:
            continue
        row = inventory.loc[index, list(INVENTORY_COLUMNS)].to_dict(); key = str(row['match_id'])
        if key in expected:
            raise ValueError('Duplicate eligible inventory identity')
        expected[key] = row
    rebuilt = []; seen = set()
    for season, raw in raw_rows:
        if int(season) not in range(2006, 2024):
            continue
        key = 'tour:' + str(raw['tourney_id']) + ':' + str(int(raw['match_num']))
        if key not in expected:
            continue
        if key in seen:
            raise ValueError('Duplicate eligible raw identity')
        seen.add(key); row = expected[key]; day = calendar_day(row['tourney_date'])
        # The only audited date correction within development seasons, applied
        # explicitly instead of importing the producer's correction function.
        raw_day = (dt.date(2019, 7, 29) if str(raw['tourney_id']) == '2019-418'
                   and str(raw['round']) not in ('Q1', 'Q2', 'Q3', 'Q4') else calendar_day(raw['tourney_date']))
        a, b = str(row['player_a_id']), str(row['player_b_id']); label = float(row['a_won'])
        winner, loser = str(raw['winner_id']), str(raw['loser_id'])
        if (a == b or label not in (0, 1) or winner != (a if label else b)
                or loser != (b if label else a) or int(row['season']) != int(season)
                or raw_day != day or str(raw['surface']) != str(row['surface'])
                or str(raw['round']) != str(row['round'])):
            raise ValueError('Historical source identity/date/surface/round/winner mismatch: ' + key)
        try:
            bo, games, sequence = literal_complete_sets(raw['score'], raw['best_of']); error = ''
        except (TypeError, KeyError, ValueError) as exc:
            bo, games, sequence, error = 0, (), (), str(exc)
        rebuilt.extend(independent_pair(day, key, str(row['surface']), winner, loser, bo, games, sequence, error))
    if set(expected) != seen:
        raise ValueError('Eligible raw source missing')
    return pd.DataFrame(rebuilt, columns=RECORD_COLUMNS).sort_values(['date', 'source_id', 'player_id']).reset_index(drop=True)


def pinned_development_rows(root=ROOT):
    """Offline, manifest-hashed, explicitly bounded file reader (never downloads)."""
    entries = []
    for name in ('history-manifest.json', 'data-manifest.json'):
        entries.extend(json.loads((root / name).read_text())['files'])
    entries = sorted((entry for entry in entries if 2006 <= int(entry['season']) <= 2023), key=lambda x: int(x['season']))
    if [int(x['season']) for x in entries] != list(range(2006, 2024)):
        raise ValueError('Pinned development-year manifest coverage')
    for entry in entries:
        path = root / 'data/raw' / (str(entry['season']) + '.csv')
        if sha256(path) != entry['sha256']:
            raise ValueError('Raw file differs from pinned manifest')
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                yield int(entry['season']), row


def read_development_inventory(path, maximum):
    metadata = pd.read_csv(path, usecols=['source', 'season', 'tourney_date'])
    keep = np.zeros(len(metadata), dtype=bool)
    for index, row in metadata.loc[metadata.source.eq('tour') & metadata.season.between(2006, 2023)].iterrows():
        day = calendar_day(row.tourney_date); check_season(day, int(row.season))
        keep[index] = day <= maximum
    return pd.read_csv(path, usecols=list(INVENTORY_COLUMNS), keep_default_na=False,
                       skiprows=lambda n: n > 0 and not keep[n - 1])


def independent_groups(history, maximum):
    required = ('date', 'source_id', 'player_id', 'opponent_id') + NUMERIC
    if (not isinstance(history, pd.DataFrame) or history.columns.duplicated().any()
            or not set(required).issubset(history)):
        raise ValueError('Qualified history schema required')
    groups = defaultdict(list); seen = set()
    for index, value in enumerate(history.date):
        day = calendar_day(value)
        if day > maximum:
            continue
        row = history.iloc[index]
        player, opponent, identity = (str(row[name]) for name in ('player_id', 'opponent_id', 'source_id'))
        if any(x.strip() in ('', 'nan', 'None') for x in (player, opponent, identity)):
            raise ValueError('Missing history identity')
        if player == opponent or (identity, player) in seen:
            raise ValueError('Repeated history or self-match')
        seen.add((identity, player))
        values = {name: float(row[name]) for name in NUMERIC}
        if any(not math.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError('Invalid historical measurement')
        if values['parsed'] not in (0, 1) or values['match_won'] not in (0, 1):
            raise ValueError('History flags are not binary')
        groups[player].append((day, identity, values))
    for group in groups.values():
        group.sort(key=lambda row: (row[0], row[1]))
    return groups


def independent_profile(history, cutoff):
    selected = [(row[2], math.exp2(-(cutoff - row[0]).days / HALF_LIFE_DAYS))
                for row in history if cutoff - dt.timedelta(days=WINDOW_DAYS) <= row[0] <= cutoff]
    parsed = [(row, weight) for row, weight in selected if row['parsed'] == 1]
    def total(name):
        return math.fsum(row[name] * weight for row, weight in parsed)
    exposures = [math.log1p(math.fsum(weight for row, weight in parsed
                   if row['best_of'] == bo and row['n_sets'] == n and row['match_won'] == won))
                 for bo, n in CATEGORIES for won in (1, 0)]
    n = math.fsum(weight for _, weight in parsed)
    opportunities = [total('prev_win'), total('prev_loss')]
    result = exposures + [
        math.log1p(math.fsum(weight for row, weight in selected if row['parsed'] == 0)),
        math.log1p(n), (total('sets_won') + 10.0) / (total('n_sets') + 20.0),
        (total('match_won') + 5.0) / (n + 10.0),
        (total('expected_ww') + 10.0) / (opportunities[0] + 20.0),
        (total('expected_lw') + 10.0) / (opportunities[1] + 20.0),
        math.log1p(opportunities[0]), math.log1p(opportunities[1])]
    # Center each source match first; summing separate large counts is not used.
    for actual, expected, denominator in (
        ('actual_ww', 'expected_ww', opportunities[0]),
        ('actual_lw', 'expected_lw', opportunities[1]),
        ('pseudo_ww', 'expected_ww', opportunities[0]),
        ('pseudo_lw', 'expected_lw', opportunities[1]),
    ):
        residual = math.fsum(weight * (row[actual] - row[expected]) for row, weight in parsed)
        result.append(residual / (20.0 + denominator))
    return np.asarray(result, dtype=float)


def independent_features(targets, history):
    """Scalar oracle for all 22 fields, in caller index order."""
    queries = independent_queries(targets)
    groups = independent_groups(history, max(q[3] for q in queries))
    profiles = {}; result = []
    for _, a, b, cutoff in queries:
        pair = []
        for player in (a, b):
            key = player, cutoff
            if key not in profiles:
                profiles[key] = independent_profile(groups.get(player, ()), cutoff)
            pair.append(profiles[key])
        result.append(pair[0] - pair[1])
    return pd.DataFrame(result, index=targets.index, columns=FEATURE_NAMES)


def independent_coverage(targets, history):
    queries = independent_queries(targets); groups = independent_groups(history, max(q[3] for q in queries))
    output = []
    for identity, a, b, cutoff in queries:
        row = {'match_id': identity, 'cutoff': cutoff.isoformat()}
        for side, player in (('a', a), ('b', b)):
            eligible = [record[2] for record in groups.get(player, ())
                        if cutoff - dt.timedelta(days=WINDOW_DAYS) <= record[0] <= cutoff]
            for field in ('parsed', 'variable_prefix', 'pseudo_changed', 'prev_win', 'prev_loss'):
                row[field + '_' + side] = int(sum(value[field] for value in eligible))
            row['unparsed_' + side] = int(sum(value['parsed'] == 0 for value in eligible))
            row['bo5_five_' + side] = int(sum(value['best_of'] == 5 and value['n_sets'] == 5 for value in eligible))
        output.append(row)
    return pd.DataFrame(output, index=targets.index)


def compare_records(expected, actual):
    keys = ['date', 'source_id', 'player_id']
    actual = actual.sort_values(keys).reset_index(drop=True)
    expected = expected.sort_values(keys).reset_index(drop=True)
    if set(actual.columns) != set(RECORD_COLUMNS) or len(actual) != len(expected):
        raise AssertionError('Complete source-record schema or population mismatch')
    error = float(np.max(np.abs(expected.loc[:, NUMERIC].to_numpy(float) - actual.loc[:, NUMERIC].to_numpy(float))))
    if error > 1e-12:
        raise AssertionError('Independent source arithmetic differs')
    for name in RECORD_COLUMNS:
        if name not in NUMERIC and expected[name].astype(str).tolist() != actual[name].astype(str).tolist():
            mismatch = np.flatnonzero(expected[name].astype(str).to_numpy() != actual[name].astype(str).to_numpy())
            raise AssertionError(f'Independent source field {name} differs at {mismatch[:3].tolist()}')
    return error


def _max_error(left, right):
    left, right = np.asarray(left, float), np.asarray(right, float)
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise AssertionError('Feature shapes or finite values differ')
    return float(np.max(np.abs(left - right))) if left.size else 0.0


def audit(output=OUT):
    output = Path(output)
    targets_path = ROOT / 'results/round3/development_targets.csv'
    inventory_path = ROOT / 'data/processed/mens_singles_2006_2025.csv'
    targets = pd.read_csv(targets_path, usecols=list(QUERY_COLUMNS), dtype={'player_a_id': str, 'player_b_id': str})
    if len(targets) != 36421 or int(targets.season.eq(2023).sum()) != 2588:
        raise AssertionError('Fixed complete development cohort changed')
    maximum = max(q[3] for q in independent_queries(targets))
    inventory = read_development_inventory(inventory_path, maximum)
    rebuilt = independent_history(targets, inventory, pinned_development_rows())
    stored = pd.read_csv(output / 'source_records.csv.gz', keep_default_na=False,
                         dtype={'player_id': str, 'opponent_id': str}, float_precision='round_trip')
    source_error = compare_records(rebuilt, stored)
    manifest = json.loads((output / 'source_manifest.json').read_text())
    qualification = json.loads((output / 'source_qualification.json').read_text())
    smoke = json.loads((output / 'feature_smoke.json').read_text())
    for path, digest in manifest['input_sha256'].items():
        if sha256(ROOT / path) != digest:
            raise AssertionError('Source input hash changed')
    for path, digest in qualification['artifact_sha256'].items():
        if sha256(ROOT / path) != digest:
            raise AssertionError('Source artifact hash changed')
    if manifest['source_code_sha256'] != sha256(ROOT / 'scripts/set_order_source_round15.py'):
        raise AssertionError('Source code changed since source build')
    source_years = [int(entry['season']) for entry in manifest['source_files']]
    if source_years != list(range(2006, 2024)):
        raise AssertionError('Unexpected raw years')
    for entry in manifest['source_files']:
        if sha256(ROOT / 'data/raw' / f"{entry['season']}.csv") != entry['sha256']:
            raise AssertionError('Manifest source hash mismatch')
    source_counts = dict(eligible_history_matches=len(rebuilt) // 2,
        parsed_history_matches=int(rebuilt.parsed.sum()) // 2,
        unparsed_history_matches=int((1 - rebuilt.parsed).sum()) // 2,
        history_player_rows=len(rebuilt), variable_prefix_matches=int(rebuilt.variable_prefix.sum()) // 2,
        pseudo_changed_matches=int(rebuilt.pseudo_changed.sum()) // 2)
    for key, value in source_counts.items():
        if qualification[key] != value:
            raise AssertionError('Source count mismatch: ' + key)
    coverage = independent_coverage(targets, rebuilt)
    stored_coverage = pd.read_csv(output / 'target_coverage.csv', keep_default_na=False)
    for name in coverage:
        if coverage[name].tolist() != stored_coverage[name].tolist():
            raise AssertionError('Independent coverage mismatch: ' + name)
    print('Independent raw source, orientation, stop rule, pseudo paths and coverage passed', flush=True)
    values = independent_features(targets, rebuilt)
    with np.load(output / 'feature_smoke.npz', allow_pickle=False) as archive:
        if archive['match_id'].tolist() != targets.match_id.tolist() or archive['columns'].tolist() != list(FEATURE_NAMES):
            raise AssertionError('Feature-smoke identity/schema mismatch')
        feature_error = _max_error(values, archive['values'])
    if feature_error > TOLERANCE:
        raise AssertionError('Independent full feature arithmetic differs')
    smoke_bindings = {'feature_sha256': output / 'feature_smoke.npz',
                     'source_records_sha256': output / 'source_records.csv.gz',
                     'feature_code_sha256': ROOT / 'scripts/set_order_features_round15.py',
                     'source_code_sha256': ROOT / 'scripts/set_order_source_round15.py',
                     'target_metadata_sha256': targets_path}
    for name, path in smoke_bindings.items():
        if smoke[name] != sha256(path):
            raise AssertionError('Feature smoke hash mismatch: ' + name)

    # Import the producer solely for interface/adversarial comparisons, never as
    # the raw-score, expectation or feature-arithmetic oracle above.
    from scripts.set_order_features_round15 import build_set_order_features
    chosen = np.unique(np.linspace(0, len(targets) - 1, 250, dtype=int))
    sample = targets.iloc[chosen].copy(); expected = values.iloc[chosen]
    original = build_set_order_features(sample, stored)
    interface_error = _max_error(original, expected)
    swapped = sample.copy()
    swapped[['player_a_id', 'player_b_id']] = swapped[['player_b_id', 'player_a_id']].to_numpy()
    swap_error = _max_error(build_set_order_features(swapped, stored), -original)
    reordered = sample.iloc[::-1]
    permutation_error = _max_error(build_set_order_features(reordered, stored).loc[sample.index], original)
    shuffled_history = stored.sample(frac=1, random_state=158).reset_index(drop=True)
    history_order_error = _max_error(build_set_order_features(sample, shuffled_history), original)
    batches = pd.concat([build_set_order_features(sample.iloc[indices], stored)
                         for indices in np.array_split(np.arange(len(sample)), 10)]).loc[sample.index]
    batch_error = _max_error(batches, original)
    poisoned = stored.copy()
    poison_date = maximum + dt.timedelta(days=1)
    future = {name: 'forbidden-payload' for name in stored.columns}
    future['date'] = poison_date.isoformat()
    poisoned = pd.concat([poisoned, pd.DataFrame([future])], ignore_index=True)
    poison_error = _max_error(build_set_order_features(sample, poisoned), original)
    all_errors = dict(source_numeric=source_error, full_feature=feature_error,
                      sampled_interface=interface_error, swap=swap_error, query_permutation=permutation_error,
                      history_permutation=history_order_error, batching=batch_error, future_payload_poison=poison_error)
    if any(value > TOLERANCE for value in all_errors.values()):
        raise AssertionError('Feature interface or time/symmetry invariance failed')
    paths = [Path(__file__), ROOT / 'scripts/set_order_source_round15.py',
             ROOT / 'scripts/set_order_features_round15.py', targets_path, inventory_path,
             ROOT / 'data-manifest.json', ROOT / 'history-manifest.json',
             output / 'source_manifest.json', output / 'source_qualification.json',
             output / 'source_records.csv.gz', output / 'target_coverage.csv',
             output / 'feature_smoke.json', output / 'feature_smoke.npz']
    report = dict(status='passed', target_rows=len(targets), validation_target_rows=2588,
        feature_columns=list(FEATURE_NAMES), source_counts=source_counts, maximum_errors=all_errors,
        source_years_opened=source_years, maximum_history_cutoff=maximum.isoformat(),
        raw_source_rebuilt=True, enumerated_prefix_expectations=True, empirical_models_fitted=0,
        final_test_evaluated=False, final_2024_2025_raw_opened=False,
        hashes={str(path.relative_to(ROOT)): sha256(path) for path in paths},
        limitations=[
            'Audits pinned provider records, not external verification of every historical score.',
            'Nominal-date T-21 is the existing information convention, not exact completion/publication time.',
            'BO3 residuals largely encode conditional first-set recovery paths; no causal or stable psychological interpretation.',
            'Controls preserve binary set multiset and format/length/outcome exposure, not all game/point margins.',
            'No optimizer or 2023 probability scoring occurred; original 326 fields are outside this feature-only audit.'])
    (output / 'feature_artifact_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('status', 'target_rows', 'source_counts', 'maximum_errors')}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    audit(parser.parse_args().output)

