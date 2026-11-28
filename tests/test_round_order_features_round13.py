"""Synthetic partial-order, temporal, and lineage checks; no model fitting."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.advanced_features import build_advanced_features, elo_probability
from scripts.round_order_features_round13 import (
    CORE_ELO_COLUMNS, REPLACED_COLUMNS, build_round_order_features,
    load_tour_history, replace_round_order_inputs,
)


def history(identifier, day, a, b, won, stage, *, event=None, surface='Hard', season=2021):
    return dict(source='tour', season=season, match_id=identifier,
        tourney_id=event or identifier.rsplit(':', 1)[0], tourney_date=day,
        player_a_id=a, player_b_id=b, a_won=won, surface=surface, round=stage)


def fixture():
    # A's earlier win precedes A-C; C's missing earlier row may be a bye or
    # an observation excluded by the original roster, which is never filled.
    rows = pd.DataFrame([
        history('2021-e:9', '2021-01-01', 'A', 'B', 1, 'SF'),
        history('2021-e:1', '2021-01-01', 'A', 'C', 1, 'F'),
        history('2021-other:1', '2021-01-01', 'D', 'E', 0, 'F'),
        history('2021-future:1', '2021-02-01', 'A', 'B', 0, 'F'),
    ])
    targets = pd.DataFrame([
        dict(season=2021, match_id='2021-target:1', tourney_date='2021-01-22',
             player_a_id='A', player_b_id='B', rank_a=10, rank_b=20, surface='Hard'),
        dict(season=2021, match_id='2021-target:2', tourney_date='2021-01-22',
             player_a_id='X', player_b_id='Y', rank_a=30, rank_b=40, surface='Clay'),
    ], index=[11, 7])
    return targets, rows


def build(targets, history, mode='safe_event_round_batch'):
    return build_round_order_features(targets, history, mode=mode)


def full_inputs(advanced):
    base = advanced.copy()
    base['format_best_of_five'] = [1., 0.]
    base['format_elo_diff'] = base.format_best_of_five*base.elo_k32_diff
    while len(base.columns) < 326:
        # concat to avoid testing pandas fragmentation rather than lineage.
        needed = 326-len(base.columns)
        extra = pd.DataFrame({f'independent_{i}_diff': np.zeros(len(base))
                              for i in range(needed)}, index=base.index)
        base = pd.concat([base, extra], axis=1)
    return base


class RoundOrderTests(unittest.TestCase):
    def test_date_control_exactly_reuses_original_advanced_formula(self):
        targets, rows = fixture()
        control = build(targets, rows, 'old_date_batch')
        old = build_advanced_features(targets, rows, first_target_season=2009)
        np.testing.assert_array_equal(control, old)
        self.assertEqual(control.shape, (2, 75))
        self.assertEqual(control.loc[11, 'elo_k32_diff'], 48.)

    def test_hand_replay_cutoff_and_form_expectation(self):
        targets, rows = fixture(); actual = build(targets, rows)
        probability = elo_probability(16.)
        expected_a = 1516.+32*(1-probability)
        self.assertAlmostEqual(actual.loc[11, 'elo_k32_diff'], expected_a-1484., places=12)
        # Original n+5 residual shrinkage; BOTH residual families use overall K32.
        residual_a = (.5+1-probability)/7
        residual_b = -.5/6
        self.assertAlmostEqual(actual.loc[11, 'form_90_residual_diff'], residual_a-residual_b)
        self.assertAlmostEqual(actual.loc[11, 'surface_form_90_residual_diff'], residual_a-residual_b)
        self.assertEqual(actual.loc[11, 'career_log_count_diff'], np.log(3)-np.log(2))
        before = targets.copy(); before['tourney_date'] = '2021-01-21'
        self.assertEqual(build(before, rows).loc[11, 'elo_k32_diff'], 0.)
        self.assertEqual(actual.loc[7, 'elo_k32_diff'], 0.)
        self.assertEqual(actual.attrs['applied_round_edition_count'], 3)

    def test_balanced_equal_rating_draw_need_not_change_elo(self):
        targets, _ = fixture()
        rows = pd.DataFrame([
            history('2021-e:9', '2021-01-01', 'A', 'B', 1, 'SF'),
            history('2021-e:2', '2021-01-01', 'C', 'D', 1, 'SF'),
            history('2021-e:1', '2021-01-01', 'A', 'C', 1, 'F'),
        ])
        # Both finalists gain the same amount in SF. The final remains 50/50;
        # chronology is not assumed to manufacture a rating difference.
        new, old = build(targets, rows), build(targets, rows, 'old_date_batch')
        np.testing.assert_array_equal(new, old)
        self.assertEqual(new.loc[11, 'elo_k32_diff'], 48.)

    def test_surface_residual_uses_overall_not_surface_expectation(self):
        targets, rows = fixture()
        warm = pd.DataFrame([history('2020-clay:1', '2020-12-01', 'A', 'Z', 1,
                                   'F', season=2020, surface='Clay')])
        rows = pd.concat([warm, rows], ignore_index=True)
        actual = build(targets, rows)
        # Overall A enters Hard SF at1516; its Hard rating enters at1500.
        first = 1-elo_probability(16.)
        a_after_first = 1516+32*first
        second = 1-elo_probability(a_after_first-1500)
        expected = (first+second)/7 - (-first)/6
        self.assertAlmostEqual(actual.loc[11, 'surface_form_90_residual_diff'], expected)
        self.assertNotAlmostEqual(actual.loc[11, 'surface_form_90_residual_diff'],
                                  (.5+1-elo_probability(16.))/7+.5/6)

    def test_history_permutation_query_order_and_exchange(self):
        targets, rows = fixture(); actual = build(targets, rows)
        shuffled = build(targets.iloc[::-1], rows.sample(frac=1, random_state=13)).loc[targets.index]
        np.testing.assert_array_equal(actual, shuffled)
        swapped = targets.copy()
        swapped[['player_a_id', 'player_b_id']] = targets[['player_b_id', 'player_a_id']].to_numpy()
        swapped[['rank_a', 'rank_b']] = targets[['rank_b', 'rank_a']].to_numpy()
        other = build(swapped, rows)
        expected = actual.copy()
        expected[[c for c in expected if c.endswith('_diff')]] *= -1
        np.testing.assert_allclose(other, expected, rtol=0, atol=1e-12)
        reversed_history = rows.copy()
        reversed_history[['player_a_id', 'player_b_id']] = rows[['player_b_id', 'player_a_id']].to_numpy()
        reversed_history['a_won'] = 1-rows.a_won
        np.testing.assert_array_equal(actual, build(targets, reversed_history))

    def test_future_target_and_sealed_payloads_do_not_enter(self):
        targets, rows = fixture(); expected = build(targets, rows)
        poisoned = rows.copy(); poisoned.loc[3, 'a_won'] = 1
        targets['a_won'] = 'not a feature'; targets['w_ace'] = object()
        np.testing.assert_array_equal(expected, build(targets, poisoned))
        forbidden = history('sealed', 'bad date', 'bad', 'bad', 'bad outcome', 'bad', season=2024)
        other_source = dict(forbidden, source='qualifying', season=2021)
        extended = pd.concat([rows, pd.DataFrame([forbidden, other_source])], ignore_index=True)
        np.testing.assert_array_equal(expected, build(targets, extended))
        targets.loc[11, 'season'] = 2024
        with self.assertRaises(ValueError):
            build(targets, rows)

    def test_unsafe_editions_keep_all_rows_in_original_batch(self):
        targets, original = fixture()
        mutations = [
            ('round_robin_present', lambda x: x.assign(round=['RR', 'F', 'F', 'F'])),
            ('unknown_round', lambda x: x.assign(round=['UNKNOWN', 'F', 'F', 'F'])),
            ('player_repeated_in_round', lambda x: x.assign(round=['SF', 'SF', 'F', 'F'])),
            ('knockout_loss_followed_by_later_round', lambda x: x.assign(a_won=[0, 1, 0, 0])),
        ]
        for reason, mutate in mutations:
            rows = mutate(original.copy())
            with self.subTest(reason=reason):
                updated, old = build(targets, rows), build(targets, rows, 'old_date_batch')
                np.testing.assert_array_equal(updated, old)
                self.assertIn(reason, updated.attrs['fallback_reason_counts'])
                self.assertEqual(updated.attrs['history_rows'], len(rows))

    def test_same_day_cross_edition_player_falls_back_entire_day(self):
        targets, rows = fixture(); rows.loc[2, 'player_a_id'] = 'A'
        updated = build(targets, rows)
        np.testing.assert_array_equal(updated, build(targets, rows, 'old_date_batch'))
        self.assertEqual(updated.attrs['date_fallbacks'][0]['players'], ['A'])
        day = [r for r in updated.attrs['edition_policies'] if r['date']=='2021-01-01']
        self.assertTrue(all(r['applied_policy']=='date_batch' for r in day))

    def test_edition_date_surface_conflicts_and_duplicate_ids_fail_closed(self):
        targets, original = fixture()
        for column, value in [('tourney_date', '2021-01-02'), ('surface', 'Clay'),
                              ('match_id', original.loc[0, 'match_id'])]:
            rows = original.copy(); rows.loc[1, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                build(targets, rows)
        bad = targets.copy(); bad.loc[11, 'tourney_date'] = '2024-01-22'
        with self.assertRaises(ValueError): build(bad, original)
        with self.assertRaises(ValueError): build(targets, original, 'unregistered_mode')

    def test_only_twenty_one_full_input_fields_change(self):
        targets, rows = fixture()
        old, new = build(targets, rows, 'old_date_batch'), build(targets, rows)
        base = full_inputs(old); saved = base.copy(deep=True)
        replaced = replace_round_order_inputs(base, old, new)
        np.testing.assert_array_equal(base, saved)
        keep = [c for c in base if c not in REPLACED_COLUMNS]
        self.assertEqual(len(CORE_ELO_COLUMNS), 20); self.assertEqual(len(keep), 305)
        np.testing.assert_array_equal(replaced[keep], base[keep])
        np.testing.assert_array_equal(replaced.format_elo_diff,
                                      replaced.format_best_of_five*replaced.elo_k32_diff)
        self.assertEqual(list(replaced), list(base))
        self.assertEqual(replaced.attrs['old_advanced_rebuild_max_abs_error'], 0.)
        bad = new.copy(); bad.loc[11, 'form_90_rate_diff'] += .001
        with self.assertRaises(ValueError): replace_round_order_inputs(base, old, bad)
        bad = base.copy(); bad.loc[11, 'format_elo_diff'] += .001
        with self.assertRaises(ValueError): replace_round_order_inputs(bad, old, new)
        bad = base.copy(); bad.loc[11, 'career_min_count'] += 1
        with self.assertRaises(ValueError): replace_round_order_inputs(bad, old, new)
        # CSV-rounding-sized differences are audited but the caller's control is
        # never overwritten with recomputed values.
        perturbed = base.copy(); perturbed.loc[11, 'elo_k32_mean'] += 1e-11
        result = replace_round_order_inputs(perturbed, old, new)
        self.assertGreater(result.attrs['old_advanced_rebuild_max_abs_error'], 0.)

    def test_two_pass_loader_never_parses_excluded_outcomes(self):
        _, rows = fixture()
        sealed = pd.DataFrame([history('2024-z:1', 'bad date', 'bad', 'bad',
                            'NOT_AN_OUTCOME', 'bad', season=2024)])
        combined = pd.concat([rows, sealed], ignore_index=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'inventory.csv'; combined.to_csv(path, index=False)
            real_read = pd.read_csv; calls = []
            def observed_read(*args, **kwargs):
                calls.append(kwargs.copy())
                return real_read(*args, **kwargs)
            with patch('scripts.round_order_features_round13.pd.read_csv', side_effect=observed_read):
                loaded = load_tour_history(path)
        self.assertEqual(calls[0]['usecols'], ['source', 'season'])
        self.assertTrue(calls[1]['skiprows'](len(combined)))
        self.assertFalse(calls[1]['skiprows'](0))
        self.assertEqual(len(loaded), len(rows))
        self.assertEqual(loaded.a_won.tolist(), rows.a_won.tolist())
        self.assertFalse(loaded.attrs['final_test_outcomes_parsed'])


if __name__ == '__main__':
    unittest.main()
