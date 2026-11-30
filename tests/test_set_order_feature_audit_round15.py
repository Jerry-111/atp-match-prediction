"""Discriminating tests for the independent Round 15 source/feature oracle."""
import datetime as dt
import itertools
import math
import unittest

import numpy as np
import pandas as pd

from scripts import audit_set_order_features_round15 as oracle
from scripts import set_order_source_round15 as source
from scripts import set_order_features_round15 as production


def query(day='2022-06-01', season=2022):
    return pd.DataFrame([dict(match_id='query', season=season, tourney_date=day,
                             player_a_id='A', player_b_id='B')], index=[7])


def history_rows(key='tour:2022-test:1', score='4-6 6-2 6-3', date='2022-05-01', bo=3):
    best_of, games, sequence = oracle.literal_complete_sets(score, bo)
    return oracle.independent_pair(date, key, 'Hard', 'A', 'B', best_of, games, sequence)


class OracleAlgebraTests(unittest.TestCase):
    def test_all_26_legal_completed_paths_and_uniform_expectations(self):
        total = 0
        for bo in (3, 5):
            needed = (bo + 1) // 2
            for n in range(needed, bo + 1):
                for bits in itertools.product((0, 1), repeat=n):
                    if sum(bits) != needed or bits[-1] != 1:
                        continue
                    for path in (bits, tuple(1 - x for x in bits)):
                        total += 1
                        with self.subTest(bo=bo, path=path):
                            values = oracle.enumerated_counts(path)
                            actual = source.transition_counts(path)
                            for key in values:
                                self.assertAlmostEqual(values[key], actual[key], places=13)
                            r, s, t, k = sum(path[:-1]), len(path) - 1 - sum(path[:-1]), path[-1], len(path) - 1
                            self.assertAlmostEqual(values['expected_ww'], r * (r - 1 + t) / k)
                            self.assertAlmostEqual(values['expected_lw'], s * (r + t) / k)
                            residual_sum = (values['actual_ww'] - values['expected_ww']
                                            + values['actual_lw'] - values['expected_lw'])
                            self.assertAlmostEqual(residual_sum, r / k - path[0])
                            for prefix in itertools.permutations(path[:-1]):
                                permuted = prefix + path[-1:]
                                self.assertLess(sum(permuted[:-1]), needed)
                                self.assertLess(len(permuted) - 1 - sum(permuted[:-1]), needed)
                                self.assertEqual(sum(permuted[:-1]), r)
        self.assertEqual(total, 26)

    def test_literal_parser_complete_advantage_sets_and_annotations(self):
        valid = [('6-4 6-3', 3), ('7-6(5) 6-7(7) 70-68', 3),
                 ('6-4 3-6 7-6(3) 6-7(4) 13-12(3)', 5)]
        invalid = [('6-4 6-3 RET', 3), ('6-4 6-3 6-1', 3), ('6-4 4-6', 3),
                   ('6-4 4-6 4-6', 3), ('6-4(1) 6-3', 3), ('6-4 [10-8]', 3),
                   ('6-4 7-4', 3), ('6-4 7-6()', 3), ('W/O', 3), ('', 3), ('6-4 6-3', 1)]
        for score, bo in valid:
            with self.subTest(score=score):
                self.assertEqual(oracle.literal_complete_sets(score, bo), source.parse_complete_sets(score, bo))
        for score, bo in invalid:
            with self.subTest(score=score):
                with self.assertRaises(ValueError):
                    oracle.literal_complete_sets(score, bo)
                with self.assertRaises(ValueError):
                    source.parse_complete_sets(score, bo)

    def test_hash_permutation_allows_identity_and_is_shared_between_sides(self):
        permutations = {oracle.independent_permutation(f'tour:2020-test:{i}', 3) for i in range(100)}
        self.assertEqual(permutations, {(0, 1), (1, 0)})
        for i in range(50):
            key = f'tour:2020-test:{i}'
            self.assertEqual(oracle.independent_permutation(key, 5), source.prefix_permutation(key, 5))
            pair = history_rows(key=key, score='6-4 3-6 7-6(5) 2-6 8-6', bo=5)
            self.assertEqual(pair[0]['prefix_permutation_json'], pair[1]['prefix_permutation_json'])
            self.assertEqual(pair[0]['pseudo_set_sequence'].translate(str.maketrans('WL', 'LW')),
                             pair[1]['pseudo_set_sequence'])
            for row in pair:
                self.assertEqual(row['set_sequence'][-1], row['pseudo_set_sequence'][-1])
                self.assertEqual(sorted(row['set_sequence']), sorted(row['pseudo_set_sequence']))

    def test_loser_channels_are_not_negative_of_winner_channels(self):
        pair = history_rows()
        w = pair[0]; loser = pair[1]
        self.assertEqual(w['actual_ww'] - w['expected_ww'], .5)
        self.assertEqual(loser['actual_ww'] - loser['expected_ww'], 0.)
        self.assertEqual(loser['actual_lw'] - loser['expected_lw'], -.5)

    def test_ten_cells_remove_format_by_result_confounder(self):
        # Old five format/length totals plus eight rates could not distinguish
        # win BO3 / lose BO5 from lose BO3 / win BO5, both full-length matches.
        a = history_rows(key='x', score='4-6 6-2 6-3', bo=3)[0]
        b = history_rows(key='y', score='4-6 6-2 3-6 6-3 6-4', bo=5)[1]
        c = history_rows(key='x', score='4-6 6-2 6-3', bo=3)[1]
        d = history_rows(key='y', score='4-6 6-2 3-6 6-3 6-4', bo=5)[0]
        def profile(rows):
            converted = [(dt.date(2022, 5, 1), row['source_id'], {k: float(row[k]) for k in oracle.NUMERIC}) for row in rows]
            return oracle.independent_profile(converted, dt.date(2022, 5, 1))
        left, right = profile([a, b]), profile([c, d])
        np.testing.assert_allclose(left[10:18], right[10:18], atol=1e-15, rtol=0)
        self.assertFalse(np.array_equal(left[:10], right[:10]))


class OracleSourceAndTimeTests(unittest.TestCase):
    def test_source_metadata_filter_precedes_outcomes_and_label_conflicts_reject(self):
        target = query()
        inventory = pd.DataFrame([dict(source='tour', season=2022, match_id='tour:2022-test:1',
            tourney_id='2022-test', tourney_date='20220501', round='R32', surface='Hard',
            player_a_id='A', player_b_id='B', a_won=1)])
        raw = dict(tourney_id='2022-test', match_num='1', tourney_date='20220501', round='R32',
                   surface='Hard', winner_id='A', loser_id='B', score='4-6 6-2 6-3', best_of='3')
        class Poison(dict):
            def __getitem__(self, key):
                if key not in ('tourney_id', 'match_num'):
                    raise AssertionError('Excluded outcome-bearing payload was read')
                return super().__getitem__(key)
        rows = [(2024, Poison()), (2022, Poison(tourney_id='2022-test', match_num='2')), (2022, raw)]
        expected = oracle.independent_history(target, inventory, rows)
        actual, _ = source.load_set_order_history(target, inventory, raw_rows=rows)
        self.assertEqual(oracle.compare_records(expected, actual), 0.)
        poisoned = inventory.copy(); poisoned.loc[0, 'a_won'] = 0
        for fn in (lambda: oracle.independent_history(target, poisoned, rows),
                   lambda: source.load_set_order_history(target, poisoned, raw_rows=rows)):
            with self.assertRaises(ValueError):
                fn()

    def test_source_future_inventory_label_is_not_accessed(self):
        inventory = pd.DataFrame([dict(source='tour', season=2022, match_id='tour:2022-test:1',
            tourney_id='2022-test', tourney_date='20220601', round='R32', surface='Hard',
            player_a_id='A', player_b_id='B', a_won='forbidden')])
        class Poison(dict):
            def __getitem__(self, key):
                if key not in ('tourney_id', 'match_num'):
                    raise AssertionError('Future score/label payload accessed')
                return super().__getitem__(key)
        raw = [(2022, Poison(tourney_id='2022-test', match_num='1'))]
        self.assertTrue(oracle.independent_history(query(), inventory, raw).empty)
        self.assertTrue(source.load_set_order_history(query(), inventory, raw_rows=raw)[0].empty)

    def test_window_endpoints_decay_and_unparsed_share_common_exposure(self):
        cutoff = dt.date(2022, 5, 11)
        rows = []
        for i, age in enumerate((0, 728, 1460, 1461, -1)):
            rows += history_rows(key=f'tour:t:{i}', date=(cutoff - dt.timedelta(days=age)).isoformat())
        rows += oracle.independent_pair(cutoff, 'tour:bad:1', 'Hard', 'A', 'B', 0, (), (), 'unsupported_score_syntax')
        history = pd.DataFrame(rows)
        actual = production.build_set_order_features(query(), history)
        independent = oracle.independent_features(query(), history)
        np.testing.assert_allclose(actual, independent, atol=1e-14, rtol=0)
        expected_n = 1.0 + .5 + 2 ** (-1460 / 728)
        self.assertAlmostEqual(actual.loc[7, 'setorder_bo3_3_win_log_diff'], math.log1p(expected_n))
        self.assertEqual(actual.loc[7, 'setorder_unparsed_log_diff'], 0.)
        self.assertAlmostEqual(actual.loc[7, 'setorder_real_after_win_diff'], .5 * expected_n / (20 + expected_n))

    def test_query_swap_batch_permutation_and_future_measurement_poison(self):
        history = pd.DataFrame(history_rows())
        queries = pd.concat([query(), query('2022-07-01').rename(index={7: 9})])
        queries.loc[9, 'match_id'] = 'second'
        expected = oracle.independent_features(queries, history)
        np.testing.assert_allclose(production.build_set_order_features(queries, history), expected, atol=1e-14)
        swapped = queries.copy()
        swapped[['player_a_id', 'player_b_id']] = swapped[['player_b_id', 'player_a_id']].to_numpy()
        np.testing.assert_array_equal(oracle.independent_features(swapped, history), -expected)
        np.testing.assert_array_equal(oracle.independent_features(queries.iloc[::-1], history).loc[queries.index], expected)
        np.testing.assert_array_equal(pd.concat([oracle.independent_features(queries.iloc[[i]], history) for i in range(2)]), expected)
        poison = {key: 'forbidden' for key in history.columns}; poison['date'] = '2023-01-01'
        history = pd.concat([history, pd.DataFrame([poison])], ignore_index=True)
        np.testing.assert_array_equal(oracle.independent_features(queries, history), expected)
        np.testing.assert_allclose(production.build_set_order_features(queries, history), expected, atol=1e-14)

    def test_target_label_and_sealed_or_inconsistent_date_rejected(self):
        history = pd.DataFrame(history_rows())
        bad = [query().assign(a_won=1), query('2024-01-01', 2024), query('2024-01-01', 2022),
               query('2021-12-24', 2022)]
        for targets in bad:
            with self.subTest(targets=targets.to_dict()):
                for fn in (oracle.independent_features, production.build_set_order_features):
                    with self.assertRaises(ValueError):
                        fn(targets, history)
        self.assertEqual(len(oracle.independent_features(query('2021-12-25', 2022), history)), 1)

    def test_duplicate_source_or_changed_paired_numeric_detected(self):
        history = pd.DataFrame(history_rows())
        with self.assertRaises(ValueError):
            oracle.independent_features(query(), pd.concat([history, history.iloc[[0]]]))
        changed = history.copy(); changed.loc[0, 'actual_ww'] += 1
        with self.assertRaises(AssertionError):
            oracle.compare_records(history, changed)


if __name__ == '__main__':
    unittest.main()
