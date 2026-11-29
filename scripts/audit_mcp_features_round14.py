"""Independent arithmetic oracle for the frozen Round14 MCP feature definition.

No production feature helper is imported. Snapshot choice is reconstructed
from declared Git times, and scalar math.fsum aggregates the six count channels.
This audits features only: no winner labels, optimizer, or prediction scores.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COUNT_COLUMNS = ('deuce_wide', 'deuce_middle', 'deuce_t', 'ad_wide', 'ad_middle', 'ad_t')
ODD_EXPOSURE = ('mcp_chart_count_log_diff', 'mcp_chart_weight_log_diff',
                'mcp_deuce_count_log_diff', 'mcp_ad_count_log_diff',
                'mcp_latest_chart_age_log_diff', 'mcp_deuce_missing_diff', 'mcp_ad_missing_diff')
EVEN_COLUMNS = ('mcp_chart_weight_log_sum', 'mcp_both_available')
ODD_DIRECTION = ('mcp_deuce_wide_diff', 'mcp_deuce_t_diff', 'mcp_ad_wide_diff',
                 'mcp_ad_t_diff', 'mcp_direction_entropy_diff')
OUTPUT_COLUMNS = ODD_EXPOSURE + EVEN_COLUMNS + ODD_DIRECTION
QUERY_COLUMNS = ('match_id', 'season', 'tourney_date', 'player_a_id', 'player_b_id')
TOLERANCE = 1e-10


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _time(value):
    result = pd.Timestamp(value)
    if pd.isna(result):
        raise ValueError('Missing timestamp')
    return result.tz_localize('UTC') if result.tzinfo is None else result.tz_convert('UTC')


def _identifier(value):
    if pd.isna(value) or str(value).strip() in ('', 'nan', 'None'):
        raise ValueError('Missing identifier')
    return str(value)


def _query_rows(targets):
    if (not isinstance(targets, pd.DataFrame) or targets.empty or 'a_won' in targets
            or targets.columns.duplicated().any() or not targets.index.is_unique
            or not set(QUERY_COLUMNS).issubset(targets)):
        raise ValueError('Nonempty label-free unique target metadata required')
    output = [];seen = set()
    for row in targets.loc[:, QUERY_COLUMNS].to_dict('records'):
        name = _identifier(row['match_id']);a = _identifier(row['player_a_id']);b = _identifier(row['player_b_id'])
        season = int(row['season']);when = pd.Timestamp(row['tourney_date'])
        if (pd.isna(when) or when.tzinfo is not None or when != when.normalize()
                or season not in range(2009, 2024) or name in seen or a == b):
            raise ValueError('Invalid development query')
        if when.year != season and not (when.year == season - 1 and when.month == 12 and when.day >= 25):
            raise ValueError('Target date/season mismatch')
        seen.add(name)
        cutoff = _time(when - pd.Timedelta(days=21))
        output.append((name, a, b, cutoff))
    return output


def _ledger(snapshots):
    rows = snapshots.to_dict('records') if isinstance(snapshots, pd.DataFrame) else list(snapshots)
    result = [];seen = set();times = set()
    for row in rows:
        identity = _identifier(row['snapshot_sha'])
        declared = _time(row['snapshot_available_utc'])
        has_author, has_committer = 'author_date' in row, 'committer_date' in row
        if has_author != has_committer:
            raise ValueError('Incomplete Git time provenance')
        if has_author:
            derived = max(_time(row['author_date']), _time(row['committer_date']))
            if declared != derived:
                raise ValueError('Snapshot availability does not equal max Git time')
        if identity in seen or declared in times:
            raise ValueError('Duplicate or time-ambiguous snapshot ledger')
        seen.add(identity);times.add(declared);result.append((declared, identity))
    result.sort()
    return result


def independent_snapshot_choices(targets, snapshots):
    """Select strictly by each query's own cutoff; author/committer are checked."""
    queries = _query_rows(targets);ledger = _ledger(snapshots)
    selected = []
    for name, _, _, cutoff in queries:
        best = None
        for available, identity in ledger:
            if available > cutoff:
                break
            best = available, identity
        selected.append({'match_id': name, 'cutoff_utc': cutoff,
                         'snapshot_sha': best[1] if best else '',
                         'snapshot_available_utc': best[0] if best else pd.NaT})
    return pd.DataFrame(selected, index=targets.index)


def _record_groups(records, choices):
    required = ('snapshot_sha', 'chart_id', 'chart_date', 'player_id', 'opponent_id') + COUNT_COLUMNS
    if (not isinstance(records, pd.DataFrame) or records.columns.duplicated().any()
            or not set(required).issubset(records)):
        raise ValueError('Qualified long-record schema required')
    selected = set(choices.snapshot_sha) - {''}
    maximum = max(choices.cutoff_utc)
    bound = {r['snapshot_sha']: r['snapshot_available_utc'].date().toordinal()
             for r in choices.to_dict('records') if r['snapshot_sha']}
    groups = collections.defaultdict(list);seen = set()
    # Filtering an unused snapshot happens before reading its measurement fields.
    for row in records.loc[records.snapshot_sha.isin(selected), required].to_dict('records'):
        date = _time(row['chart_date'])
        if date != date.normalize():
            raise ValueError('Non-calendar chart date')
        if date > maximum:
            continue
        snap = str(row['snapshot_sha']);identity = _identifier(row['chart_id'])
        player = _identifier(row['player_id']);opponent = _identifier(row['opponent_id'])
        ordinal = date.date().toordinal()
        if ordinal > bound[snap]:
            raise ValueError('Postdated chart in qualified input')
        key = snap, identity, player
        if key in seen or player == opponent:
            raise ValueError('Repeated chart/player or self-match')
        seen.add(key)
        vector = []
        for column in COUNT_COLUMNS:
            count = float(row[column])
            if not math.isfinite(count) or count < 0 or count != math.floor(count):
                raise ValueError('Direction count must be a finite nonnegative integer')
            vector.append(count)
        groups[(snap, player)].append((ordinal, identity, tuple(vector)))
    for group in groups.values():
        group.sort(key=lambda r: (r[0], r[1]))
    return groups


def _manual_profile(rows, cutoff_ordinal):
    valid = [r for r in rows if r[0] <= cutoff_ordinal]
    ages = [cutoff_ordinal - r[0] for r in valid]
    # Independent scalar arithmetic, not the production vectorized profile.
    weights = [math.exp(-math.log(2.0) * age / 728.0) for age in ages]
    totals = [math.fsum(r[2][column] * weight for r, weight in zip(valid, weights)) for column in range(6)]
    court_totals = [math.fsum(totals[:3]), math.fsum(totals[3:])]
    probabilities = [(totals[k] + 10.0) / (court_totals[k // 3] + 30.0) for k in range(6)]
    entropy = math.fsum(-value * math.log(value) for value in probabilities) / 2.0
    age = min(min(ages), 3650) if ages else 3650
    exposure = (math.log1p(len(valid)), math.log1p(math.fsum(weights)),
                math.log1p(court_totals[0]), math.log1p(court_totals[1]), math.log1p(age),
                float(court_totals[0] == 0), float(court_totals[1] == 0))
    directions = (probabilities[0], probabilities[2], probabilities[3], probabilities[5], entropy)
    return exposure, directions, (math.fsum(court_totals) > 0)


def independent_features(targets, records, snapshots):
    """Recompute all fourteen fields from independent dict/scalar aggregation."""
    queries = _query_rows(targets)
    choices = independent_snapshot_choices(targets, snapshots)
    groups = _record_groups(records, choices)
    profiles = {};output = []
    for (_, a, b, cutoff), choice in zip(queries, choices.to_dict('records')):
        ordinal = cutoff.date().toordinal();snap = choice['snapshot_sha'];pair = []
        for player in (a, b):
            key = snap, player, ordinal
            if key not in profiles:
                profiles[key] = _manual_profile(groups.get((snap, player), ()), ordinal)
            pair.append(profiles[key])
        left, right = pair
        values = [x-y for x,y in zip(left[0],right[0])]
        values += [left[0][1]+right[0][1], float(left[2] and right[2])]
        values += [x-y for x,y in zip(left[1],right[1])]
        output.append(values)
    result = pd.DataFrame(output, index=targets.index, columns=OUTPUT_COLUMNS, dtype=float)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError('Nonfinite independent feature')
    result.attrs['oracle'] = 'independent scalar math.fsum; fixed 728/30/3650'
    return result


def _max_error(a,b):
    a,b = np.asarray(a),np.asarray(b)
    if a.shape != b.shape:
        raise AssertionError('Array shape mismatch')
    return float(np.max(np.abs(a-b), initial=0))


def audit(output=ROOT/'results/round14'):
    output=Path(output);manifest_path=output/'source_manifest.json';manifest=json.loads(manifest_path.read_text())
    source_audit_path=output/'source_artifact_audit.json'
    source_audit=json.loads(source_audit_path.read_text())
    if source_audit.get('status') != 'passed_source_mechanics_only' or source_audit['source_manifest_sha256'] != _sha(manifest_path):
        raise AssertionError('Independent source audit/manifest binding missing')
    # Source qualification is independently certified in a separate audit.
    qualification=json.loads((output/'source_qualification.json').read_text())
    targets_path=ROOT/'results/round3/development_targets.csv'
    if source_audit['targets_sha256'] != _sha(targets_path):
        raise AssertionError('Source-audited targets changed')
    target_metadata=pd.read_csv(targets_path,usecols=list(QUERY_COLUMNS),dtype={'match_id':str,'player_a_id':str,'player_b_id':str})
    record_path=output/'qualified_charts.csv.gz'
    expected_record_hash=qualification['artifact_sha256'][str(record_path.relative_to(ROOT))]
    if _sha(record_path)!=expected_record_hash:
        raise AssertionError('Qualified record hash changed')
    records=pd.read_csv(record_path,dtype={'snapshot_sha':str,'player_id':str,'opponent_id':str})
    smoke_path=output/'feature_smoke.npz';smoke_json_path=output/'feature_smoke.json'
    smoke=json.loads(smoke_json_path.read_text());arrays=np.load(smoke_path,allow_pickle=False)
    if smoke['feature_sha256'] != _sha(smoke_path):
        raise AssertionError('Smoke array checksum mismatch')
    if not np.array_equal(arrays['match_id'],target_metadata.match_id.to_numpy()):
        raise AssertionError('Smoke target order mismatch')
    if arrays['columns'].tolist()!=list(OUTPUT_COLUMNS):
        raise AssertionError('Smoke feature schema mismatch')
    if smoke['source_manifest_sha256']!=_sha(manifest_path):
        raise AssertionError('Smoke manifest binding changed')
    production_path=ROOT/'scripts/mcp_features_round14.py'
    if smoke['source_code_sha256']!=_sha(production_path):
        raise AssertionError('Smoke production source binding changed')
    rebuilt=independent_features(target_metadata,records,manifest['snapshots'])
    error=_max_error(rebuilt,arrays['values'])
    if error>TOLERANCE:
        raise AssertionError(f'Independent feature error {error}')
    decisions=independent_snapshot_choices(target_metadata,manifest['snapshots'])
    saved_choices=pd.read_csv(output/'target_snapshot_coverage.csv',keep_default_na=False,dtype=str)
    if decisions.snapshot_sha.tolist()!=saved_choices.snapshot_sha.tolist():
        raise AssertionError('Independent snapshot selection mismatch')
    reversed_targets=target_metadata.rename(columns={'player_a_id':'player_b_id','player_b_id':'player_a_id'})
    mirrored=independent_features(reversed_targets,records,manifest['snapshots'])
    odd=list(ODD_EXPOSURE+ODD_DIRECTION)
    exchange=max(_max_error(rebuilt[odd],-mirrored[odd]),_max_error(rebuilt[list(EVEN_COLUMNS)],mirrored[list(EVEN_COLUMNS)]))
    permuted=independent_features(target_metadata.iloc[::-1],records.iloc[::-1],manifest['snapshots'][::-1]).loc[target_metadata.index]
    permutation=_max_error(rebuilt,permuted)
    # Invalid payloads must stay unread if their entire snapshot or chart is future.
    poison={column:'UNREADABLE_FUTURE_COUNT' for column in COUNT_COLUMNS}
    future_snapshot={'snapshot_sha':'future_synthetic','snapshot_available_utc':'2025-01-02T00:00:00Z',
                     'author_date':'2025-01-01T00:00:00Z','committer_date':'2025-01-02T00:00:00Z'}
    future_record={'snapshot_sha':'future_synthetic','chart_id':'future_synthetic','chart_date':'DO_NOT_PARSE',
                   'player_id':'a','opponent_id':'b',**poison}
    selected=decisions.snapshot_sha.loc[decisions.snapshot_sha.ne('')].iloc[-1]
    future_chart={'snapshot_sha':selected,'chart_id':'future_chart','chart_date':'2023-12-31',
                  'player_id':'a','opponent_id':'b',**poison}
    attacked=pd.concat([records,pd.DataFrame([future_record,future_chart])],ignore_index=True)
    poisoned=independent_features(target_metadata,attacked,manifest['snapshots']+[future_snapshot])
    future_error=_max_error(rebuilt,poisoned)
    # Recompute many single-query batches, including each snapshot's first user.
    sample=decisions.groupby('snapshot_sha',sort=False).head(1).index.tolist()
    batch_error=0.
    for position in sample:
        one=independent_features(target_metadata.loc[[position]],records,manifest['snapshots'])
        batch_error=max(batch_error,_max_error(one,rebuilt.loc[[position]]))
    if max(exchange,permutation,future_error,batch_error)>TOLERANCE:
        raise AssertionError('Feature invariant failure')
    no_snapshot=decisions.snapshot_sha.eq('')
    if not np.array_equal(rebuilt.loc[no_snapshot].to_numpy(),np.zeros((int(no_snapshot.sum()),14))):
        raise AssertionError('Pre-source targets are not neutral')
    result={'schema_version':1,'status':'passed_independent_feature_arithmetic','models_fitted':0,'new_predictions_scored':0,
            'final_2024_2025_raw_opened':False,'production_feature_helpers_imported':False,
            'target_rows':len(target_metadata),'feature_columns':14,'scalar_values_checked':int(rebuilt.size),
            'qualified_long_rows':len(records),'source_snapshots':len(manifest['snapshots']),
            'selected_snapshots':decisions.snapshot_sha.ne('').groupby(decisions.snapshot_sha).any().sum().item(),
            'targets_without_snapshot':int(no_snapshot.sum()),'max_feature_abs_error':error,
            'max_exchange_abs_error':exchange,'max_permutation_abs_error':permutation,
            'max_future_poison_abs_error':future_error,'max_single_query_batch_abs_error':batch_error,
            'single_query_batches_checked':len(sample),'tolerance':TOLERANCE,
            'source_audit_status':source_audit.get('status'),
            'input_sha256':{str(p.relative_to(ROOT)):_sha(p) for p in [targets_path,record_path,manifest_path,source_audit_path,
                              output/'source_qualification.json',smoke_path,smoke_json_path,production_path,Path(__file__)]},
            'limits':['Independent arithmetic uses already independently qualified provider counters; it does not re-certify raw points.',
                      'Git availability remains the approved source-publication assumption, not an independent archive.',
                      'No fitting, prediction accuracy, old 326-field design rebuild, or optimizer replay in this feature-only audit.']}
    (output/'feature_artifact_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='input_sha256'},indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/round14')
    audit(parser.parse_args().output)
