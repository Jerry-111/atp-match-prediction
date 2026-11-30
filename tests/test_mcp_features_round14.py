"""Temporal and exchange invariants for the new conditional source features."""
import numpy as np
import pandas as pd
import pytest

from scripts.mcp_features_round14 import (
    COUNTS, COVERAGE_ODD, DIRECTION_ODD, build_mcp_features, snapshot_choices,
)


def queries():
    return pd.DataFrame({
        'match_id': ['q1', 'q2', 'q3'], 'season': [2020, 2020, 2020],
        'tourney_date': ['2020-01-22', '2020-02-22', '2020-01-22'],
        'player_a_id': ['a', 'a', 'c'], 'player_b_id': ['b', 'b', 'd'],
    }, index=[8, 3, 19])


def snapshots():
    result = [
        dict(snapshot_sha='old', snapshot_available_utc='2019-12-31T12:00:00Z'),
        dict(snapshot_sha='new', snapshot_available_utc='2020-02-01T00:00:00Z'),
    ]
    for row in result:
        row['author_date'] = row['committer_date'] = row['snapshot_available_utc']
    return result


def records():
    rows = []
    for snapshot, wide in [('old', 30), ('new', 60)]:
        for player, opponent, vector in [('a', 'b', [wide, 0, 0, 0, 0, 30]),
                                         ('b', 'a', [0, 30, 0, 0, 30, 0])]:
            rows.append(dict(snapshot_sha=snapshot, chart_id='chart',
                             chart_date='2019-12-31', player_id=player,
                             opponent_id=opponent, **dict(zip(COUNTS, vector))))
    return pd.DataFrame(rows)


def test_each_query_has_its_own_available_snapshot_and_future_revision_cannot_backfill():
    choice = snapshot_choices(queries(), snapshots())
    assert choice.snapshot_sha.tolist() == ['old', 'new', 'old']
    first = build_mcp_features(queries(), records(), snapshots())
    poisoned = records()
    poisoned.loc[poisoned.snapshot_sha.eq('new'), list(COUNTS)] = 99999
    changed = build_mcp_features(queries(), poisoned, snapshots())
    np.testing.assert_array_equal(first.loc[[8, 19]], changed.loc[[8, 19]])
    assert not np.array_equal(first.loc[3], changed.loc[3])


def test_future_snapshot_payload_and_future_chart_payload_not_inspected():
    q = queries().iloc[[0]]
    expected = build_mcp_features(q, records(), snapshots())
    late = dict(snapshot_sha='future', chart_id='later', chart_date='2025-01-01',
                player_id='a', opponent_id='b', **dict.fromkeys(COUNTS, 'UNREADABLE'))
    late_time = '2025-02-01T00:00:00Z'
    snapshots_late = snapshots() + [dict(snapshot_sha='future', snapshot_available_utc=late_time,
                                        author_date=late_time, committer_date=late_time)]
    actual = build_mcp_features(q, pd.concat([records(), pd.DataFrame([late])]), snapshots_late)
    np.testing.assert_array_equal(expected, actual)
    late.update(snapshot_sha='old', chart_date='2020-02-01')
    actual = build_mcp_features(q, pd.concat([records(), pd.DataFrame([late])]), snapshots())
    np.testing.assert_array_equal(expected, actual)


def test_known_counts_half_life_and_uniform_prior_can_be_hand_checked():
    q = queries().iloc[[0]].copy()
    # Exactly 728 days from source match to the 2020-01-01 cutoff.
    r = records().loc[records().snapshot_sha.eq('old')].copy()
    r['chart_date'] = '2018-01-03'
    result = build_mcp_features(q, r, snapshots()).iloc[0]
    # Decayed directions are 15 and prior mass is 10 in each cell.
    assert result.mcp_deuce_wide_diff == pytest.approx(15 / 45)
    assert result.mcp_deuce_t_diff == pytest.approx(0.)
    assert result.mcp_ad_t_diff == pytest.approx(15 / 45)
    assert result.mcp_chart_weight_log_sum == pytest.approx(2 * np.log1p(.5))
    assert result.mcp_direction_entropy_diff == pytest.approx(0.)


def test_player_exchange_negates_only_odd_fields_and_prior_only_is_neutral():
    q = queries()
    expected = build_mcp_features(q, records(), snapshots())
    reversed_q = q.rename(columns={'player_a_id': 'player_b_id', 'player_b_id': 'player_a_id'})
    mirrored = build_mcp_features(reversed_q, records(), snapshots())
    odd = [*COVERAGE_ODD, *DIRECTION_ODD]
    even = [c for c in expected if c not in odd]
    np.testing.assert_array_equal(expected[odd], -mirrored[odd])
    np.testing.assert_array_equal(expected[even], mirrored[even])
    np.testing.assert_array_equal(expected.loc[19], np.zeros(len(expected.columns)))
    earlier = q.iloc[[0]].copy()
    earlier['season'], earlier['tourney_date'] = 2010, '2010-02-01'
    np.testing.assert_array_equal(build_mcp_features(earlier, records(), snapshots()), np.zeros((1, 14)))


def test_row_permutation_batching_and_future_query_do_not_change_features():
    q = queries()
    full = build_mcp_features(q, records(), snapshots())
    permuted = build_mcp_features(q.iloc[::-1], records().iloc[::-1], snapshots()[::-1]).loc[q.index]
    batched = pd.concat([build_mcp_features(q.loc[[i]], records(), snapshots()) for i in q.index])
    np.testing.assert_array_equal(full, permuted)
    np.testing.assert_array_equal(full, batched)


def test_declared_publication_mismatch_and_equal_time_are_rejected():
    inconsistent = snapshots()
    inconsistent[0]['committer_date'] = '2020-02-01T00:00:00Z'
    with pytest.raises(ValueError, match='max of declared'):
        snapshot_choices(queries(), inconsistent)
    tied = snapshots()
    tied[1] = dict(tied[0], snapshot_sha='another')
    with pytest.raises(ValueError, match='equal-time'):
        snapshot_choices(queries(), tied)


@pytest.mark.parametrize('change', ['duplicate', 'negative', 'fraction', 'nan', 'postdated'])
def test_bad_admissible_counts_or_identity_are_rejected(change):
    r = records()
    if change == 'duplicate':
        r = pd.concat([r, r.iloc[[0]]])
    elif change == 'postdated':
        r.loc[0, 'chart_date'] = '2020-01-01'
    else:
        r['deuce_wide'] = r.deuce_wide.astype(float)
        r.loc[0, 'deuce_wide'] = {'negative': -1, 'fraction': .5, 'nan': np.nan}[change]
    with pytest.raises(ValueError):
        build_mcp_features(queries(), r, snapshots())


@pytest.mark.parametrize('change', ['label', 'final_season', 'final_date', 'duplicate_query', 'self_match'])
def test_query_contract_prevents_label_and_holdout_use(change):
    q = queries()
    if change == 'label':
        q['a_won'] = [1, 0, 1]
    elif change == 'final_season':
        q.loc[8, 'season'] = 2024
    elif change == 'final_date':
        q.loc[8, ['season', 'tourney_date']] = [2023, '2024-01-01']
    elif change == 'duplicate_query':
        q.loc[3, 'match_id'] = 'q1'
    else:
        q.loc[8, 'player_b_id'] = 'a'
    with pytest.raises(ValueError):
        build_mcp_features(q, records(), snapshots())
