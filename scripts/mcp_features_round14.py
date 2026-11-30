"""Label-free, per-query historical MCP direction and exposure features.

Counts are the provider's Total final-recorded serve-direction counters, not
win rates or counts of every attempted serve. Source qualification is separate.
"""
from __future__ import annotations

from bisect import bisect_right
from math import log1p

import numpy as np
import pandas as pd

VERSION = 'mcp-final-recorded-direction-v1'
HALF_LIFE_DAYS = 728.
PRIOR_PER_COURT = 30.
MAX_AGE_DAYS = 3650
COUNTS = ('deuce_wide', 'deuce_middle', 'deuce_t', 'ad_wide', 'ad_middle', 'ad_t')
COVERAGE_ODD = (
    'mcp_chart_count_log_diff', 'mcp_chart_weight_log_diff',
    'mcp_deuce_count_log_diff', 'mcp_ad_count_log_diff',
    'mcp_latest_chart_age_log_diff', 'mcp_deuce_missing_diff', 'mcp_ad_missing_diff',
)
COVERAGE_EVEN = ('mcp_chart_weight_log_sum', 'mcp_both_available')
DIRECTION_ODD = (
    'mcp_deuce_wide_diff', 'mcp_deuce_t_diff',
    'mcp_ad_wide_diff', 'mcp_ad_t_diff', 'mcp_direction_entropy_diff',
)
COVERAGE_INTERACTIONS = (
    ('elo_k32_diff', 'mcp_chart_weight_log_sum'),
    ('log_rank_diff', 'mcp_chart_weight_log_sum'),
    ('elo_k32_diff', 'mcp_both_available'),
)
FEATURE_NAMES = (*COVERAGE_ODD, *COVERAGE_EVEN, *DIRECTION_ODD)


def _ids(series, name):
    if series.isna().any():
        raise ValueError(f'Missing {name}')
    values = series.astype(str)
    if values.str.strip().isin(('', 'nan', 'None')).any():
        raise ValueError(f'Blank {name}')
    return values


def _queries(targets):
    required = ('match_id', 'season', 'tourney_date', 'player_a_id', 'player_b_id')
    if (not isinstance(targets, pd.DataFrame) or targets.empty
            or targets.columns.duplicated().any() or not targets.index.is_unique
            or not set(required).issubset(targets) or 'a_won' in targets):
        raise ValueError('Nonempty, uniquely indexed, label-free query metadata required')
    frame = targets.loc[:, required].copy()
    if not pd.to_numeric(frame.season, errors='coerce').isin(range(2009, 2024)).all():
        raise ValueError('Unique development targets only; final test remains sealed')
    for name in ('match_id', 'player_a_id', 'player_b_id'):
        frame[name] = _ids(frame[name], name)
    days = pd.to_datetime(frame.tourney_date, errors='raise')
    seasons = frame.season.astype(int)
    season_dates = days.dt.year.eq(seasons) | (
        days.dt.year.eq(seasons - 1) & days.dt.month.eq(12) & days.dt.day.ge(25))
    if (days.isna().any() or days.dt.tz is not None
            or not days.eq(days.dt.normalize()).all()
            or not season_dates.all() or frame.match_id.duplicated().any()
            or frame.player_a_id.eq(frame.player_b_id).any()):
        raise ValueError('Valid whole nominal dates and distinct player identities required')
    frame['cutoff'] = (days - pd.Timedelta(days=21)).dt.tz_localize('UTC')
    return frame


def snapshot_choices(targets, snapshots):
    """Choose each row's snapshot independently of labels and other queries."""
    queries = _queries(targets)
    ledger = pd.DataFrame(snapshots).copy()
    needed = {'snapshot_sha', 'snapshot_available_utc', 'author_date', 'committer_date'}
    if not needed.issubset(ledger) or ledger.columns.duplicated().any():
        raise ValueError('Snapshot identities and declared availability required')
    ledger = ledger.loc[:, sorted(needed)]
    ledger['snapshot_sha'] = _ids(ledger.snapshot_sha, 'snapshot_sha')
    ledger['snapshot_available_utc'] = pd.to_datetime(ledger.snapshot_available_utc, utc=True)
    author = pd.to_datetime(ledger.author_date, utc=True)
    committer = pd.to_datetime(ledger.committer_date, utc=True)
    if (author.isna().any() or committer.isna().any()
            or not ledger.snapshot_available_utc.eq(pd.concat([author, committer], axis=1).max(axis=1)).all()):
        raise ValueError('Availability must equal max of declared author and committer times')
    if ledger.snapshot_available_utc.isna().any() or ledger.snapshot_sha.duplicated().any():
        raise ValueError('Unique snapshots with valid declared times required')
    if ledger.snapshot_available_utc.duplicated().any():
        raise ValueError('Ambiguous equal-time snapshots are not admitted')
    ledger = ledger.sort_values(['snapshot_available_utc', 'snapshot_sha'])
    times = ledger.snapshot_available_utc.tolist()
    ids = ledger.snapshot_sha.tolist()
    selected, selected_times = [], []
    for cutoff in queries.cutoff:
        position = bisect_right(times, cutoff) - 1
        selected.append(ids[position] if position >= 0 else '')
        selected_times.append(times[position] if position >= 0 else pd.NaT)
    return pd.DataFrame({
        'match_id': queries.match_id,
        'cutoff_utc': queries.cutoff,
        'snapshot_sha': selected,
        'snapshot_available_utc': pd.to_datetime(selected_times, utc=True),
    }, index=targets.index)


def _admissible_records(records, choices):
    required = ('snapshot_sha', 'chart_id', 'chart_date', 'player_id', 'opponent_id', *COUNTS)
    if (not isinstance(records, pd.DataFrame) or records.columns.duplicated().any()
            or not set(required).issubset(records)):
        raise ValueError('Qualified long chart records required')
    # Filter snapshot metadata before touching future snapshot measurements.
    selected = set(choices.snapshot_sha) - {''}
    frame = records.loc[records.snapshot_sha.isin(selected), required].copy()
    if frame.empty:
        return frame.assign(chart_date=pd.to_datetime([], utc=True))
    frame['chart_date'] = pd.to_datetime(frame.chart_date, utc=True)
    if frame.chart_date.isna().any() or not frame.chart_date.eq(frame.chart_date.dt.normalize()).all():
        raise ValueError('Chart dates must be complete calendar days')
    frame = frame.loc[frame.chart_date.le(choices.cutoff_utc.max())].copy()
    if frame.empty:
        return frame
    for name in ('chart_id', 'player_id', 'opponent_id'):
        frame[name] = _ids(frame[name], name)
    available = choices.drop_duplicates('snapshot_sha').set_index('snapshot_sha').snapshot_available_utc
    bounds = frame.snapshot_sha.map(available).dt.normalize()
    if frame.chart_date.gt(bounds).any():
        raise ValueError('Qualified source contains a postdated chart')
    if (frame.duplicated(['snapshot_sha', 'chart_id', 'player_id']).any()
            or frame.player_id.eq(frame.opponent_id).any()):
        raise ValueError('Unique qualified chart/player rows with distinct opponents required')
    values = frame.loc[:, COUNTS].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (values < 0).any()
            or not np.equal(values, np.floor(values)).all()):
        raise ValueError('Direction counters must be finite nonnegative integers')
    frame.loc[:, COUNTS] = values
    return frame


def _profile(frame, cutoff):
    if frame is None or frame.empty:
        counts = np.zeros(6)
        chart_count, effective_charts, latest_age = 0, 0., MAX_AGE_DAYS
    else:
        eligible = frame.loc[frame.chart_date.le(cutoff)]
        ages = (cutoff - eligible.chart_date).dt.days.to_numpy(dtype=float)
        weights = np.exp2(-ages / HALF_LIFE_DAYS)
        counts = (eligible.loc[:, COUNTS].to_numpy(dtype=float) * weights[:, None]).sum(axis=0)
        chart_count, effective_charts = len(eligible), float(weights.sum())
        latest_age = min(int(ages.min()), MAX_AGE_DAYS) if len(ages) else MAX_AGE_DAYS
    opportunities = counts.reshape(2, 3).sum(axis=1)
    probabilities = (counts.reshape(2, 3) + PRIOR_PER_COURT / 3.) / (opportunities[:, None] + PRIOR_PER_COURT)
    entropy = float(-(probabilities * np.log(probabilities)).sum(axis=1).mean())
    exposure = np.array([
        log1p(chart_count), log1p(effective_charts),
        log1p(opportunities[0]), log1p(opportunities[1]), log1p(latest_age),
        float(opportunities[0] == 0), float(opportunities[1] == 0),
    ])
    direction = np.array([probabilities[0, 0], probabilities[0, 2],
                          probabilities[1, 0], probabilities[1, 2], entropy])
    return exposure, direction, bool(opportunities.sum() > 0)


def build_mcp_features(targets, records, snapshots):
    """Return fourteen fields in original target order without reading labels."""
    queries = _queries(targets)
    choices = snapshot_choices(targets, snapshots)
    admitted = _admissible_records(records, choices)
    groups = {key: frame.sort_values(['chart_date', 'chart_id']) for key, frame in
              admitted.groupby(['snapshot_sha', 'player_id'], sort=False)}
    cache = {}
    output = []
    for index, query in queries.iterrows():
        snapshot = choices.at[index, 'snapshot_sha']
        profiles = []
        for player in (query.player_a_id, query.player_b_id):
            key = (snapshot, player, query.cutoff)
            if key not in cache:
                cache[key] = _profile(groups.get((snapshot, player)), query.cutoff)
            profiles.append(cache[key])
        a, b = profiles
        exposure = a[0] - b[0]
        even = np.array([a[0][1] + b[0][1], float(a[2] and b[2])])
        output.append(np.concatenate([exposure, even, a[1] - b[1]]))
    result = pd.DataFrame(output, index=targets.index, columns=FEATURE_NAMES, dtype=float)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError('Nonfinite MCP feature')
    result.attrs.update(
        version=VERSION, lag_days=21, half_life_days=HALF_LIFE_DAYS,
        prior_per_court=PRIOR_PER_COURT, max_age_days=MAX_AGE_DAYS,
        direction_semantics='provider Total final-recorded serve direction; conditional on known direction',
        source_timing='conditional Git publication proxy; not independent archival certification',
        selected_snapshots=sorted(set(choices.snapshot_sha) - {''}),
        queries_without_snapshot=int(choices.snapshot_sha.eq('').sum()),
        odd_columns=[*COVERAGE_ODD, *DIRECTION_ODD],
        even_columns=list(COVERAGE_EVEN), final_test_evaluated=False,
    )
    return result
