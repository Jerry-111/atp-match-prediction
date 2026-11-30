import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from scripts.audit_mcp_source_round14 import (
    AGG_HEADER, META_HEADER, DIRECTIONS, HISTORY_COLUMNS,
    IndependentTourIndex, independent_metadata, independent_totals,
    independent_qualified, independent_assignments, independent_coverage,
    load_tour_metadata, event_key, EVENT_POLICY_PATH, exclude_postdated_charts,
)


MID = '20190512-M-Example-F-Ada_Alpha-Ben_Beta'


def encoded(header, rows):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode('latin1')


def metadata_row(mid=MID):
    return [mid, 'Ada Alpha', 'Ben Beta', 'R', 'L', 'M', '20190512',
            'Example', 'F', '', 'Centre', 'Hard', 'Jos\xe9', '3', '1', 'volunteer']


def stat_rows(mid=MID):
    result = []
    for player in (1, 2):
        first, second = [player]*12, [2*player]*12
        for label, values in [('Total', [3*player]*12), ('1', first), ('2', second)]:
            result.append([mid, f'{player} {label}']+values)
    return result


def history_row(match_id='tour:2019-e:1', **changes):
    row = dict(source='tour', season=2019, match_id=match_id, tourney_id='2019-e', tourney_name='Example',
        tourney_date='2019-05-06', surface='Hard', round='F', player_a_id='B',
        player_b_id='A', player_a_name='Ben Beta', player_b_name='Ada Alpha')
    row.update(changes)
    return row


class Poison:
    def __str__(self):
        raise AssertionError('Forbidden payload read')

    def __float__(self):
        raise AssertionError('Forbidden payload read')


class SourceAuditTests(unittest.TestCase):
    def test_totals_not_components_or_duplicates_are_counted(self):
        rows = stat_rows()
        payload = encoded(AGG_HEADER, rows+[r+['']*5 for r in rows])
        totals, diag = independent_totals(payload)
        self.assertEqual(totals[MID], ((3,)*6, (6,)*6))
        self.assertEqual(len(diag['duplicate_rows']), 6)
        self.assertEqual(diag['padding_rows'], 6)

    def test_conflicting_duplicate_quarantines_whole_match(self):
        rows = stat_rows(); duplicate = rows[0].copy(); duplicate[2] += 1
        result, diag = independent_totals(encoded(AGG_HEADER, rows+[duplicate]))
        self.assertEqual(result, {})
        self.assertIn(MID, diag['rejected_ids'])

    def test_bad_unused_component_still_invalidates_chart(self):
        rows = stat_rows(); rows[1][2] += 1
        self.assertEqual(independent_totals(encoded(AGG_HEADER, rows))[0], {})

    def test_two_totals_can_exist_without_unused_strata(self):
        totals, diag = independent_totals(encoded(AGG_HEADER, [r for r in stat_rows() if 'Total' in r[1]]))
        self.assertIn(MID, totals)
        self.assertEqual(diag['incomplete_component_chart_ids'], [MID])

    def test_metadata_nonessential_encoding_and_strict_quotes(self):
        good = encoded(META_HEADER, [metadata_row()])
        self.assertIn(MID, independent_metadata(good)[0])
        broken = good.replace(b'Centre', b'Court "open')
        self.assertEqual(independent_metadata(broken)[0], {})
        missing = metadata_row(); missing[1] = ''
        self.assertEqual(independent_metadata(encoded(META_HEADER, [missing]))[0], {})

    def test_conflicting_metadata_duplicate_not_first_row_wins(self):
        rows = [metadata_row(), metadata_row()]; rows[1][11] = 'Clay'
        self.assertEqual(independent_metadata(encoded(META_HEADER, rows))[0], {})

    def test_orientation_ignores_outcomes_and_future_payload(self):
        current = history_row(a_won=Poison(), score=Poison())
        future = history_row('future', season=2024, player_a_name=Poison(),
                             tourney_date=Poison(), a_won=Poison())
        index = IndependentTourIndex(pd.DataFrame([current, future]))
        meta, _ = independent_metadata(encoded(META_HEADER, [metadata_row()]))
        match, reason = index.resolve(meta[MID])
        self.assertIsNone(reason)
        self.assertEqual((match['player_1_id'], match['player_2_id']), ('A', 'B'))
        swapped = history_row(player_a_name='Ada Alpha', player_b_name='Ben Beta',
                               player_a_id='A', player_b_id='B', a_won=Poison())
        match2, _ = IndependentTourIndex(pd.DataFrame([swapped])).resolve(meta[MID])
        self.assertEqual(match, match2)

    def test_surface_cannot_break_ambiguous_identity(self):
        frame = pd.DataFrame([history_row(), history_row('second', surface='Clay')])
        meta, _ = independent_metadata(encoded(META_HEADER, [metadata_row()]))
        self.assertEqual(IndependentTourIndex(frame).resolve(meta[MID]), (None, 'ambiguous_match'))
        frame = pd.DataFrame([history_row(surface='Clay')])
        self.assertEqual(IndependentTourIndex(frame).resolve(meta[MID]), (None, 'surface_conflict'))

    def test_olympic_chart_is_not_a_recent_tour_rematch(self):
        row = metadata_row(); row[7] = 'Olympics'
        meta, _ = independent_metadata(encoded(META_HEADER, [row]))
        index = IndependentTourIndex(pd.DataFrame([history_row(tourney_name='Cincinnati Masters')]))
        self.assertEqual(index.resolve(meta[MID]), (None, 'excluded_event'))

    def test_fixed_event_dictionary_examples(self):
        import json
        policy = json.loads(EVENT_POLICY_PATH.read_text())
        for example in policy['positive_examples']:
            with self.subTest(example=example):
                self.assertEqual(event_key(example['mcp_name'], policy), example['canonical'])
                self.assertEqual(event_key(example['tour_name'], policy), example['canonical'])
        for example in policy['negative_examples']:
            with self.subTest(example=example):
                self.assertNotEqual(event_key(example['mcp_name'], policy), event_key(example['tour_name'], policy))

    def test_later_roster_never_resolves_historical_names(self):
        meta, _ = independent_metadata(encoded(META_HEADER, [metadata_row()]))
        future = history_row(season=2021, tourney_date='2021-05-06')
        self.assertEqual(IndependentTourIndex(pd.DataFrame([future])).resolve(meta[MID]), (None, 'no_match'))
        outside = history_row(tourney_date='2019-04-21')
        self.assertEqual(IndependentTourIndex(pd.DataFrame([outside])).resolve(meta[MID]), (None, 'no_match'))

    def test_distinct_chart_ids_cannot_count_one_source_twice(self):
        second = MID.replace('-Example-', '-AlternativeName-')
        meta, _ = independent_metadata(encoded(META_HEADER, [metadata_row(), metadata_row(second)]))
        totals, _ = independent_totals(encoded(AGG_HEADER, stat_rows()+stat_rows(second)))
        result, diag = independent_qualified(meta, totals, IndependentTourIndex(pd.DataFrame([history_row()])))
        self.assertEqual(result, [])
        self.assertEqual({r['reason'] for r in diag['rejected_joins']}, {'source_match_reused'})

    def test_each_target_own_midnight_cutoff_and_both_git_dates(self):
        target = pd.DataFrame([dict(match_id='early', season=2019, tourney_date='2019-01-07',
                                    player_a_id='A', player_b_id='B'),
                               dict(match_id='later', season=2019, tourney_date='2019-05-27',
                                    player_a_id='A', player_b_id='B')])
        ledger = [dict(commit_sha='one', author_date='2019-05-05T00:00:00Z',
                       committer_date='2019-05-06T00:00:00Z'),
                  dict(commit_sha='two', author_date='2019-05-06T00:00:01Z',
                       committer_date='2019-05-05T00:00:00Z')]
        result = independent_assignments(target, ledger)
        self.assertEqual(result.snapshot_sha.tolist(), ['', 'one'])
        self.assertEqual(result.cutoff_utc.iloc[1], '2019-05-06T00:00:00+00:00')

    def test_chart_date_guard_and_missing_snapshot_preserve_targets(self):
        target = pd.DataFrame([dict(match_id='early', season=2019, tourney_date='2019-05-20',
                                    player_a_id='A', player_b_id='B'),
                               dict(match_id='later', season=2019, tourney_date='2019-06-03',
                                    player_a_id='A', player_b_id='B')])
        ledger = [dict(commit_sha='one', author_date='2019-01-01T00:00:00Z',
                       committer_date='2019-01-01T00:00:00Z')]
        assignment = independent_assignments(target, ledger)
        chart = dict(chart_date='2019-05-12', player_1_id='A', player_2_id='B')
        chart.update({f'p{p}_{key}': p for p in (1, 2) for key in DIRECTIONS})
        covered = independent_coverage(assignment, {'one': [chart]})
        self.assertEqual(covered.chart_count_a.tolist(), [0, 1])
        self.assertEqual(covered.direction_opportunities_b.tolist(), [0, 12])
        missing = independent_coverage(assignment, {})
        self.assertEqual(len(missing), 2)
        self.assertTrue((missing.chart_count_a == 0).all())

    def test_chart_cannot_postdate_declared_snapshot_day(self):
        rows = {'future': {'chart_date': '2019-05-13'}, 'same': {'chart_date': '2019-05-12'}}
        accepted, rejected = exclude_postdated_charts(rows, '2019-05-12T00:00:00Z')
        self.assertEqual(set(accepted), {'same'})
        self.assertEqual(rejected, ['future'])

    def test_loader_never_requests_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'inventory.csv'
            pd.DataFrame([history_row(a_won='POISON'), history_row('final', season=2024,
                player_a_name='FINAL_PAYLOAD', a_won='NEVER_READ')]).to_csv(path, index=False)
            actual = pd.read_csv
            requests = []
            def spy(*args, **kwargs):
                requests.append(kwargs.get('usecols'))
                return actual(*args, **kwargs)
            with patch('scripts.audit_mcp_source_round14.pd.read_csv', side_effect=spy):
                result = load_tour_metadata(path)
            self.assertEqual(len(result), 1)
            self.assertEqual(set(result), set(HISTORY_COLUMNS))
            self.assertTrue(all('a_won' not in request for request in requests))


if __name__ == '__main__':
    unittest.main()
