import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from scripts.multibook_features import QUOTE_COLUMNS, correction_features, raw_comparison, snapshot_features
from scripts.probe_multibook_source import fetch_probes, inspect_payload, plan_probes, validate_plan


def fixture():
    targets = pd.DataFrame(dict(match_id=['m1', 'm2', 'm3'], season=[2023]*3,
        player_a_id=['a']*3, player_b_id=['b']*3,
        prediction_time_utc=['2023-06-01T12:00:00Z']*3,
        match_start_utc=['2023-06-02T12:00:00Z']*3), index=[7, 8, 9])
    quotes = pd.DataFrame([
        ['m1', 'a', 'b', 'Pinnacle', 'match_winner', '2023-06-01T11:00:00Z', 2., 3.],
        ['m1', 'a', 'b', 'Marathonbet', 'match_winner', '2023-06-01T11:00:00Z', 1.5, 3.],
        ['m2', 'a', 'b', 'Pinnacle', 'match_winner', '2023-06-01T11:00:00Z', 2., 2.],
    ], columns=QUOTE_COLUMNS)
    return targets, quotes


def test_bookwise_devig_then_mean_and_exact_fallback():
    t, q = fixture()
    f, chosen, audit = snapshot_features(t, q)
    assert f.index.equals(t.index) and len(f) == 3
    assert f.loc[7, 'primary_probability'] == pytest.approx(.6)
    assert f.loc[7, 'consensus_probability'] == pytest.approx((.6+2/3)/2)
    assert f.bookmaker_count.tolist() == [2, 1, 0]
    assert audit['primary_covered'] == 2 and audit['multibook_covered'] == 1
    p = raw_comparison(f, [.7, .6, .4])
    assert p.loc[9, 'primary'] == p.loc[9, 'consensus'] == .4
    assert p.loc[8, 'primary'] == p.loc[8, 'consensus'] == .5


def test_player_orientation_reversal_complements_probabilities():
    t, q = fixture()
    f, _, _ = snapshot_features(t, q)
    rt = t.rename(columns={'player_a_id':'player_b_id', 'player_b_id':'player_a_id'})
    rq = q.rename(columns={'player_a_id':'player_b_id', 'player_b_id':'player_a_id',
                           'odds_a':'odds_b', 'odds_b':'odds_a'})
    reverse, _, _ = snapshot_features(rt, rq)
    for col in ['primary_probability', 'consensus_probability']:
        np.testing.assert_allclose(f[col]+reverse[col], 1, atol=1e-15, rtol=0)
    for col in ['primary_logit_diff', 'consensus_logit_diff', 'consensus_shift_diff']:
        np.testing.assert_allclose(f[col], -reverse[col], atol=1e-15, rtol=0)
    for col in ['disagreement_std', 'disagreement_range', 'bookmaker_count']:
        np.testing.assert_allclose(f[col], reverse[col], atol=1e-15, rtol=0)
    np.testing.assert_allclose(correction_features(f, [.3, -.2, .5]),
                               -correction_features(reverse, [-.3, .2, -.5]), atol=1e-15)
    np.testing.assert_array_equal(correction_features(f, [.3, -.2, .5]).loc[[8, 9]], np.zeros((2, 3)))


def test_future_stale_and_outcome_poison_do_not_change_forecasts():
    t, q = fixture()
    f, _, _ = snapshot_features(t, q)
    future = q.iloc[[0]].assign(quote_time_utc='2023-06-01T12:01:00Z', odds_a=1000.)
    stale = q.iloc[[1]].assign(quote_time_utc='2023-05-01T00:00:00Z', bookmaker='Other', odds_b=1000.)
    changed, _, audit = snapshot_features(t.assign(a_won=99),
        pd.concat([q, future, stale]).assign(winner='poison', score='6-0'))
    pd.testing.assert_frame_equal(f, changed)
    assert audit['outside_time_window'] == 2


def test_latest_eligible_quote_and_identical_duplicate_handling():
    t, q = fixture()
    update = q.iloc[[0]].assign(quote_time_utc='2023-06-01T12:00:00Z', odds_a=3., odds_b=2.)
    f, _, _ = snapshot_features(t, pd.concat([q, q, update]))
    assert f.loc[7, 'primary_probability'] == pytest.approx(.4)
    assert f.loc[7, 'bookmaker_count'] == 2
    conflict = q.iloc[[0]].assign(odds_a=4.)
    with pytest.raises(ValueError, match='Conflicting'):
        snapshot_features(t, pd.concat([q, conflict]))


def test_invalid_odds_and_primary_missing_keep_targets():
    t, q = fixture()
    q.loc[0, 'odds_a'] = 1.
    f, _, audit = snapshot_features(t, q)
    assert len(f) == len(t) and audit['invalid_paired_odds'] == 1
    assert f.loc[7, 'bookmaker_count'] == 1
    assert f.loc[7, 'primary_available'] == f.loc[7, 'multibook_available'] == 0
    p = raw_comparison(f, [.73, .6, .4])
    assert p.loc[7, 'consensus'] == .73
    empty, _, _ = snapshot_features(t, q.iloc[:0])
    p = raw_comparison(empty, [.73, .6, .4])
    np.testing.assert_array_equal(p.consensus, [.73, .6, .4])


@pytest.mark.parametrize('fault', ['holdout', 'bad_year', 'orientation', 'market', 'naive_time', 'late_decision'])
def test_ambiguous_or_leaking_inputs_are_rejected(fault):
    t, q = fixture()
    if fault == 'holdout': t['season'] = 2024
    if fault == 'bad_year': t['season'] = 2021
    if fault == 'orientation': q.loc[0, 'player_a_id'] = 'b'
    if fault == 'market': q.loc[0, 'market'] = 'total_games'
    if fault == 'naive_time': q.loc[0, 'quote_time_utc'] = '2023-06-01T11:00:00'
    if fault == 'late_decision': t['prediction_time_utc'] = t.match_start_utc
    with pytest.raises(ValueError): snapshot_features(t, q)


def probe_fixture():
    return pd.DataFrame([dict(match_id=f'{year}-{surface}-{i}', season=year, surface=surface,
        player_a_name=f'A {i}', player_b_name=f'B {surface}', tourney_date=f'{year}-06-01')
        for year in (2021, 2022, 2023) for surface in ('Hard', 'Clay', 'Grass') for i in range(3)])


def test_probe_plan_is_label_blind_and_deterministic():
    data = probe_fixture()
    plan = plan_probes(data)
    assert len(plan) == 18
    assert plan == plan_probes(data.sample(frac=1, random_state=158).assign(a_won=99))
    validate_plan(plan)
    plan[0]['query']['year'] = 2024
    with pytest.raises(ValueError): validate_plan(plan)


def test_missing_key_stops_before_network_or_directory_creation(tmp_path):
    with patch('urllib.request.build_opener') as network:
        with pytest.raises(ValueError, match='no requests'):
            fetch_probes(plan_probes(probe_fixture()), tmp_path/'missing', key='')
        network.assert_not_called()
    assert not (tmp_path/'missing').exists()


def test_single_and_multiple_match_response_shapes_remain_unverified():
    market = {'Full Time Result': {'Pinnacle': [{'od1': '2', 'od2': '3'}],
                                   'Marathonbet': [{'od1': '2.1', 'od2': '2.9'}]}}
    single = inspect_payload({'success': True, 'result': market})
    assert single['shape'] == 'flat' and single['source_groups'] == 1
    assert single['source_match_keys'] == [] and single['both_books']
    multiple = inspect_payload({'success': True, 'result': {'1-2-3-4': market, '2-1-5-6': market}})
    assert multiple['source_groups'] == 2 and multiple['quote_counts']['Marathonbet'] == 2
    assert not multiple['identity_verified']
    assert inspect_payload({'success': True, 'result': {}})['source_groups'] == 0


def test_bad_response_is_not_silently_counted_as_no_coverage():
    with pytest.raises(ValueError): inspect_payload({'success': False, 'result': {}})
    with pytest.raises(ValueError): inspect_payload({'success': True, 'result': {'unknown': {}}})
