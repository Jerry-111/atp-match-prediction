"""Small independent counterexamples for the historical round-order hypothesis."""
from datetime import date
import unittest

import numpy as np
import pandas as pd

from scripts.audit_round_order_round13 import (
    CORE_FIELDS, REPLACED_FIELDS, Match, IndependentRatings, expectation,
    independent_eligibility, independent_history, verify_replacement,
    independent_selection, MODES, REFERENCE,
)


def game(number, a, b, stage, *, event='2020-1', day='2020-01-01', won=1, surface='Hard'):
    return Match(date.fromisoformat(day), f'tour:{event}:{number}', event, a, b, won, surface, stage)


def target(day='2020-01-22', a='A', b='C', surface='Hard'):
    return dict(tourney_date=day, player_a_id=a, player_b_id=b, surface=surface, rank_a=10, rank_b=20)


def inventory(matches):
    return pd.DataFrame([dict(match_id=r.identifier, source='tour', season=int(r.event[:4]),
        tourney_id=r.event, tourney_date=r.day.isoformat(), player_a_id=r.a, player_b_id=r.b,
        a_won=r.won, surface=r.surface, round=r.round) for r in matches])


class RoundOrderOracleTests(unittest.TestCase):
    def test_hand_calculated_bye_and_two_round_updates(self):
        rows = [game(1, 'A', 'B', 'R16'), game(2, 'A', 'C', 'QF')]
        ordinary, replay = IndependentRatings(rows, 'date'), IndependentRatings(rows, 'round')
        self.assertTrue(replay.decisions['2020-1']['eligible'])  # Missing earlier round is a valid bye/gap.
        old, new = ordinary.features(target()), replay.features(target())
        self.assertEqual(old['elo_k32_diff'], 48.)
        increment = 32 * (1 - expectation(16.))
        self.assertAlmostEqual(new['elo_k32_diff'], 16 + 2 * increment)
        self.assertEqual(new['career_log_count_sum'], old['career_log_count_sum'])
        self.assertEqual(new['surface_career_min_count'], 1)
        self.assertEqual(len(new), 75)

    def test_same_round_order_is_exchangeable(self):
        rows = [game(1, 'A', 'B', 'SF'), game(2, 'C', 'D', 'SF'), game(3, 'A', 'C', 'F')]
        a, b = IndependentRatings(rows, 'round'), IndependentRatings(rows[::-1], 'round')
        self.assertEqual(a.features(target()), b.features(target()))

    def test_bad_paths_fall_back_without_dropping_matches(self):
        fixtures = {
            'RR': [game(1, 'A', 'B', 'RR'), game(2, 'B', 'C', 'RR')],
            'unknown': [game(1, 'A', 'B', 'R12')],
            'duplicate': [game(1, 'A', 'B', 'QF'), game(2, 'A', 'C', 'QF')],
            'after_loss': [game(1, 'A', 'B', 'QF', won=0), game(2, 'A', 'C', 'SF')],
        }
        for label, rows in fixtures.items():
            with self.subTest(label=label):
                a, b = IndependentRatings(rows, 'date'), IndependentRatings(rows, 'round')
                self.assertFalse(b.decisions['2020-1']['eligible'])
                self.assertEqual(a.features(target()), b.features(target()))
                self.assertEqual(sum(len(v) for k, v in b.observed.items() if k[0] == 'overall'), 2 * len(rows))

    def test_cross_event_shared_player_falls_back_for_whole_date(self):
        rows = [game(1, 'A', 'B', 'R16'), game(1, 'A', 'C', 'QF', event='2020-2'),
                game(1, 'D', 'E', 'R16', event='2020-3'), game(2, 'D', 'F', 'QF', event='2020-3')]
        replay = IndependentRatings(rows, 'round')
        self.assertEqual(replay.unsafe_days, {date(2020, 1, 1)})
        self.assertFalse(replay.replayed_match_ids)
        self.assertEqual(replay.features(target(a='D', b='F')),
                         IndependentRatings(rows, 'date').features(target(a='D', b='F')))

    def test_surface_residual_uses_overall_expectation(self):
        rows = [game(1, 'A', 'D', 'F', surface='Clay'),
                game(1, 'A', 'B', 'F', day='2020-02-01', event='2020-2')]
        values = IndependentRatings(rows, 'round').features(target(day='2020-02-22', b='B'))
        self.assertAlmostEqual(values['surface_form_90_residual_diff'], (1 - expectation(16.)) / 3)
        self.assertNotAlmostEqual(values['surface_form_90_residual_diff'], 1 / 6)

    def test_cutoff_endpoint_and_target_label_independence(self):
        rows = [game(1, 'A', 'B', 'R16'), game(2, 'A', 'C', 'QF')]
        state = IndependentRatings(rows, 'round')
        self.assertEqual(state.features(target('2020-01-21'))['elo_k32_diff'], 0.)
        self.assertGreater(state.features(target('2020-01-22'))['elo_k32_diff'], 0.)
        clean = state.features(target())
        poisoned = target(); poisoned['a_won'] = object(); poisoned['score'] = object()
        self.assertEqual(clean, state.features(poisoned))

    def test_future_and_sealed_labels_not_read(self):
        rows = inventory([game(1, 'A', 'B', 'F'), game(1, 'A', 'C', 'F', event='2020-2', day='2020-08-01')])
        rows['a_won'] = rows.a_won.astype(object); rows.loc[1, 'a_won'] = object()
        final = rows.iloc[[0]].copy(); final['season'] = 2024; final['tourney_date'] = 'DO NOT PARSE'; final['a_won'] = object()
        joined = pd.concat([rows, final], ignore_index=True)
        actual = independent_history(joined, date(2020, 2, 1))
        self.assertEqual(len(actual), 1)
        self.assertEqual(actual[0].identifier, rows.loc[0, 'match_id'])

    def test_inconsistent_edition_metadata_fails_before_outcomes(self):
        rows = inventory([game(1, 'A', 'B', 'R16'), game(2, 'A', 'C', 'QF', day='2020-01-02')])
        rows['a_won'] = [object(), object()]
        with self.assertRaisesRegex(ValueError, 'edition'):
            independent_history(rows, date(2020, 2, 1))

    def test_swap_symmetry_for_all_75_fields(self):
        state = IndependentRatings([game(1, 'A', 'B', 'R16'), game(2, 'A', 'C', 'QF')], 'round')
        a = target(); b = dict(a, player_a_id='C', player_b_id='A', rank_a=20, rank_b=10)
        before, after = state.features(a), state.features(b)
        for name in before:
            self.assertAlmostEqual(after[name], -before[name] if name.endswith('_diff') else before[name])

    def test_exact_21_field_lineage_and_format_interaction(self):
        rows = [game(1, 'A', 'B', 'R16'), game(2, 'A', 'C', 'QF')]
        old = pd.DataFrame([IndependentRatings(rows, 'date').features(target())])
        new = pd.DataFrame([IndependentRatings(rows, 'round').features(target())])
        base = old.copy(); base['format_best_of_five'] = 1.
        base['format_elo_diff'] = old.elo_k32_diff
        base = pd.concat([base, pd.DataFrame({f'other_{i}': [float(i)] for i in range(326 - len(base.columns))})], axis=1)
        updated = base.copy(); updated.loc[:, list(CORE_FIELDS)] = new[list(CORE_FIELDS)]
        updated['format_elo_diff'] = new.elo_k32_diff
        self.assertEqual(verify_replacement(base, old, new, updated)['unchanged_fields'], 305)
        self.assertEqual(len(REPLACED_FIELDS), 21)
        bad = updated.copy(); bad.loc[0, 'other_0'] += 1
        with self.assertRaises(AssertionError): verify_replacement(base, old, new, bad)
        bad = updated.copy(); bad['format_elo_diff'] = base.format_elo_diff
        with self.assertRaises(AssertionError): verify_replacement(base, old, new, bad)

    def test_independent_integer_gate_and_frozen_reference(self):
        rows = pd.DataFrame({'match_id': [f'm{i}' for i in range(2530)],
                             'season': [2020, 2021] + [2022] * 2528, 'a_won': 1})
        p = pd.DataFrame(.499, index=rows.index, columns=[*MODES, REFERENCE])
        p.loc[:1, MODES[1]] = .501
        p.loc[2:13, MODES[1]] = .501
        result = independent_selection(rows, p)
        self.assertEqual(result['net_correct'], 12)
        self.assertFalse(result['gate_passed'])
        self.assertEqual(result['recommended'], REFERENCE)
        p.loc[14, MODES[1]] = .501
        self.assertTrue(independent_selection(rows, p)['gate_passed'])

    def test_descriptive_raw_elo_and_2023_cannot_enter_selector(self):
        rows = pd.DataFrame({'match_id': [f'm{i}' for i in range(2530)],
                             'season': [2020, 2021] + [2022] * 2528, 'a_won': 1})
        p = pd.DataFrame(.5, index=rows.index, columns=[*MODES, REFERENCE])
        with self.assertRaises(ValueError):
            independent_selection(rows, p.assign(raw_k32_safe_event_round_batch=1.))
        rows.loc[0, 'season'] = 2023
        with self.assertRaises(ValueError): independent_selection(rows, p)


if __name__ == '__main__':
    unittest.main()
