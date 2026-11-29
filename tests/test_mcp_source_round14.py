import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.mcp_source_round14 import (
    AGG_HEADER, DIRECTIONS, INVENTORY_COLUMNS, LONG_COLUMNS, META_HEADER,
    build_coverage, build_identity_index, canonical_ledger, event_key, EVENT_RULES_PATH, load_inventory_metadata,
    parse_metadata, parse_serve_direction, qualify_snapshot, select_snapshots,
)


EVENT_RULES = json.loads(EVENT_RULES_PATH.read_text())
SHA = 'a' * 40
SNAP = dict(snapshot_sha=SHA, snapshot_available_utc='2018-08-10T12:00:00Z')
CID = '20180805-M-Test-F-Alice-Bob'
TOTAL1 = [2, 1, 1, 3, 1, 2] + [0] * 6
TOTAL2 = [1, 4, 3, 2, 5, 1] + [0] * 6


def payload(header, rows):
    s = io.StringIO(); w = csv.writer(s, lineterminator='\n'); w.writerow(header); w.writerows(rows)
    return s.getvalue().encode('latin1')


def mrow(**changes):
    data = dict(zip(META_HEADER, [CID, 'Alice', 'Bob', 'R', 'R', 'M', '20180805',
                                'Test', 'F', '', 'Court', 'Hard', 'Umpire', '3', '1', 'Volunteer']))
    data.update(changes)
    return [data[k] for k in META_HEADER]


def arows(chart=CID, components=True):
    output = []
    for side, total in ((1, TOTAL1), (2, TOTAL2)):
        output.append([chart, f'{side} Total'] + total)
        if components:
            first = [x // 2 for x in total]; second = [x-y for x,y in zip(total,first)]
            output.extend([[chart, f'{side} 1'] + first, [chart, f'{side} 2'] + second])
    return output


def history(**changes):
    row = dict(source='tour', season='2018', match_id='tour:2018-1:1', tourney_id='2018-1', tourney_name='Test',
               tourney_date='20180801', round='F', surface='Hard', player_a_id='B2',
               player_b_id='A1', player_a_name='Bob', player_b_name='Alice')
    row.update(changes)
    return pd.DataFrame([row])


def targets():
    return pd.DataFrame([dict(match_id='2018-2:1', season='2018', tourney_date='2018-09-01',
                              player_a_id='A1', player_b_id='B2')], index=[9])


def ledger(sha=SHA, author='2018-08-10T00:00:00Z', committer='2018-08-10T12:00:00Z'):
    return dict(snapshot_sha=sha, author_date=author, committer_date=committer)


class MCPSourceTests(unittest.TestCase):
    def parsed(self):
        return parse_metadata(payload(META_HEADER, [mrow()]))[0], parse_serve_direction(payload(AGG_HEADER, arows()))[0]

    def test_total_exact_duplicates_padding_and_components(self):
        rows = arows(); rows += [r + [''] * 5 for r in rows]
        totals, diag = parse_serve_direction(payload(AGG_HEADER, rows))
        self.assertEqual(totals[CID][1], dict(zip(DIRECTIONS, TOTAL1[:6])))
        self.assertEqual(len(diag['exact_duplicates']), 6)
        self.assertEqual(len(diag['empty_padding_rows']), 6)
        self.assertEqual(diag['component_total_groups_checked'], 2)
        self.assertFalse(diag['quarantine'])

    def test_unused_component_conflict_rejects_whole_chart(self):
        rows = arows(); altered = list(rows[1]); altered[2] += 1; rows.append(altered)
        totals, diag = parse_serve_direction(payload(AGG_HEADER, rows))
        self.assertFalse(totals)
        self.assertIn('conflicting_aggregate_row', [r['reason'] for r in diag['quarantine']])

    def test_total_component_identity_and_missing_unused_rows(self):
        totals, _ = parse_serve_direction(payload(AGG_HEADER, arows(components=False)))
        self.assertIn(CID, totals)
        rows = arows(); rows[1][2] += 1
        self.assertFalse(parse_serve_direction(payload(AGG_HEADER, rows))[0])
        self.assertFalse(parse_serve_direction(payload(AGG_HEADER, arows(components=False)[:1]))[0])

    def test_noninteger_negative_and_nonempty_padding(self):
        for value in (-1, '1.0', 'nan', ''):
            rows = arows(); rows[0][2] = value
            with self.subTest(value=value): self.assertFalse(parse_serve_direction(payload(AGG_HEADER, rows))[0])
        rows = arows(); rows[0].append('extra')
        self.assertFalse(parse_serve_direction(payload(AGG_HEADER, rows))[0])

    def test_strict_physical_metadata_and_all_key_conflicts(self):
        damaged = payload(META_HEADER, [mrow()]) + (CID + ',Alice,Bob,R,R,M,20180805,Test,F,,"Court,Hard,U,3,1,V\n').encode()
        records, diag = parse_metadata(damaged)
        self.assertFalse(records);self.assertIn('malformed_csv', [r['reason'] for r in diag['quarantine']])
        for key, value in [('Surface','Clay'), ('Round','SF'), ('Player 1','Other')]:
            with self.subTest(key=key):
                self.assertFalse(parse_metadata(payload(META_HEADER, [mrow(),mrow(**{key:value})]))[0])

    def test_quotes_inside_unquoted_fields_are_rejected(self):
        valid = payload(META_HEADER, [mrow()])
        for bad in ('Cour"t', 'Co"ur"t'):
            broken = valid.replace(b',Court,Hard,', (',' + bad + ',Hard,').encode())
            with self.subTest(bad=bad):
                self.assertFalse(parse_metadata(broken)[0])
        # Proper CSV-escaped quotes remain valid.
        self.assertIn(CID, parse_metadata(payload(META_HEADER, [mrow(Court='A "Court"')]))[0])

    def test_no_implicit_identity_repair_and_nonkey_bytes(self):
        self.assertFalse(parse_metadata(payload(META_HEADER, [mrow(**{'Player 1':''})]))[0])
        self.assertFalse(parse_metadata(payload(META_HEADER, [mrow(**{'Player 1':'Alïce'})]))[0])
        records, diag = parse_metadata(payload(META_HEADER, [mrow(Court='Café'), mrow(Court='Other')]))
        self.assertIn(CID, records);self.assertEqual(len(diag['nonkey_metadata_variations']),1)

    def test_pair_date_round_identity_and_long_orientation(self):
        metadata, totals = self.parsed()
        table, diag = qualify_snapshot(metadata, totals, build_identity_index(history()), SNAP, EVENT_RULES)
        self.assertEqual(list(table.player_id), ['A1','B2'])
        self.assertEqual(list(table.opponent_id), ['B2','A1'])
        self.assertEqual(table.iloc[0][list(DIRECTIONS)].tolist(), TOTAL1[:6])
        self.assertEqual(diag['qualified_chart_count'], 1)
        for changes in ({'tourney_date':'20180806'}, {'tourney_date':'20180715'}, {'round':'SF'}):
            self.assertTrue(qualify_snapshot(metadata, totals, build_identity_index(history(**changes)), SNAP, EVENT_RULES)[0].empty)
        edge = history(tourney_date='20180716')
        self.assertEqual(len(qualify_snapshot(metadata, totals, build_identity_index(edge), SNAP, EVENT_RULES)[0]),2)

    def test_surface_must_not_resolve_ambiguous_candidate(self):
        metadata, totals = self.parsed()
        duplicate = history(match_id='tour:2018-3:1',tourney_id='2018-3',surface='Clay')
        h = pd.concat([history(),duplicate],ignore_index=True)
        table, diag = qualify_snapshot(metadata, totals, build_identity_index(h), SNAP, EVENT_RULES)
        self.assertTrue(table.empty);self.assertEqual(diag['quarantine'][0]['reason'],'ambiguous_identity_candidates')
        table, diag = qualify_snapshot(metadata, totals, build_identity_index(history(surface='Clay')), SNAP, EVENT_RULES)
        self.assertTrue(table.empty);self.assertEqual(diag['quarantine'][0]['reason'],'surface_conflict')

    def test_future_roster_labels_and_inventory_order_irrelevant(self):
        metadata, totals = self.parsed(); base = history();base['a_won']='POISON'
        future = history(season='2023',match_id='tour:2023-1:1',tourney_id='2023-1',tourney_date='20230101',player_a_id='NEW')
        h = pd.concat([future,base],ignore_index=True)
        actual = qualify_snapshot(metadata, totals, build_identity_index(h), SNAP, EVENT_RULES)[0]
        expected = qualify_snapshot(metadata, totals, build_identity_index(history()), SNAP, EVENT_RULES)[0]
        pd.testing.assert_frame_equal(actual, expected)

    def test_multiple_charts_one_source_rejected(self):
        cid2 = CID.replace('20180805','20180806')
        metadata, _ = parse_metadata(payload(META_HEADER, [mrow(),mrow(match_id=cid2,Date='20180806')]))
        totals, _ = parse_serve_direction(payload(AGG_HEADER, arows()+arows(cid2)))
        table, diag = qualify_snapshot(metadata, totals, build_identity_index(history()), SNAP, EVENT_RULES)
        self.assertTrue(table.empty)
        self.assertEqual({r['reason'] for r in diag['quarantine']},{'multiple_chart_ids_for_source_match'})

    def test_event_rules_and_olympics_false_unique_candidate(self):
        for item in EVENT_RULES['positive_examples']:
            self.assertEqual(event_key(item['mcp_name'],EVENT_RULES),item['canonical'])
            self.assertEqual(event_key(item['tour_name'],EVENT_RULES),item['canonical'])
        for item in EVENT_RULES['negative_examples']:
            left=event_key(item['mcp_name'],EVENT_RULES);right=event_key(item['tour_name'],EVENT_RULES)
            self.assertFalse(left and right and left==right)
        metadata,totals=self.parsed()
        metadata[CID]['Tournament']='Olympics'
        table,diag=qualify_snapshot(metadata,totals,build_identity_index(history(tourney_name='Cincinnati Masters')),SNAP,EVENT_RULES)
        self.assertTrue(table.empty)
        self.assertEqual(diag['quarantine'][0]['reason'],'event_name_conflict_or_unsupported')
        # Event name cannot silently resolve the two-date-window candidates either.
        metadata[CID]['Tournament']='Test'
        h=pd.concat([history(),history(match_id='tour:2018-9:1',tourney_id='2018-9',tourney_name='Other')])
        table,diag=qualify_snapshot(metadata,totals,build_identity_index(h),SNAP,EVENT_RULES)
        self.assertTrue(table.empty);self.assertEqual(diag['quarantine'][0]['reason'],'ambiguous_identity_candidates')

    def test_postdated_chart_rejected_same_day_allowed(self):
        metadata, totals = self.parsed()
        old = dict(SNAP,snapshot_available_utc='2018-08-04T23:59:59Z')
        table, diag = qualify_snapshot(metadata,totals,build_identity_index(history()),old,EVENT_RULES)
        self.assertTrue(table.empty);self.assertEqual(diag['quarantine'][0]['reason'],'postdated_chart')
        same = dict(SNAP,snapshot_available_utc='2018-08-05T00:00:00Z')
        self.assertEqual(len(qualify_snapshot(metadata,totals,build_identity_index(history()),same,EVENT_RULES)[0]),2)

    def test_asof_uses_max_dates_cutoff_midnight_and_each_row(self):
        q = targets();q.loc[10] = dict(match_id='2018-2:2',season='2018',tourney_date='2018-08-20',player_a_id='A1',player_b_id='B2')
        good=ledger();future=ledger('b'*40,author='2018-08-12T00:00:00Z',committer='2018-01-01T00:00:00Z')
        plan=select_snapshots(q,[future,good]);self.assertEqual(plan.snapshot_sha.tolist(),[SHA,''])
        later=ledger('c'*40,author='2023-01-01T00:00:00Z',committer='2023-01-01T00:00:00Z')
        pd.testing.assert_frame_equal(plan,select_snapshots(q,[good,later,future]))
        exact=ledger('d'*40,author='2018-08-11T00:00:00Z',committer='2018-08-11T00:00:00Z')
        self.assertEqual(select_snapshots(targets(),[good,exact]).snapshot_sha.iloc[0],'d'*40)
        exact['committer_date']='2018-08-11T00:00:01Z'
        self.assertEqual(select_snapshots(targets(),[good,exact]).snapshot_sha.iloc[0],SHA)

    def test_coverage_cutoff_and_missing_snapshot_no_replacement(self):
        metadata, totals=self.parsed();table,_=qualify_snapshot(metadata,totals,build_identity_index(history()),SNAP,EVENT_RULES)
        q=targets();plan=select_snapshots(q,[ledger()]);result=build_coverage(q,plan,table)
        self.assertEqual(result.chart_count_a.iloc[0],1);self.assertEqual(result.direction_opportunities_b.iloc[0],sum(TOTAL2[:6]))
        future=table.copy();future['chart_date']='2018-08-12';future['chart_id']='future'
        pd.testing.assert_frame_equal(result,build_coverage(q,plan,pd.concat([table,future],ignore_index=True)))
        later=ledger('b'*40,author='2018-08-11T00:00:00Z',committer='2018-08-11T00:00:00Z')
        empty=build_coverage(q,select_snapshots(q,[ledger(),later]),table)
        self.assertEqual(empty.chart_count_a.iloc[0],0)
        q['a_won']='UNUSED';pd.testing.assert_frame_equal(result,build_coverage(q,plan,table))
        bad=plan.copy();bad.index=[1]
        with self.assertRaises(ValueError):build_coverage(q,bad,table)

    def test_two_pass_inventory_sealed_values_never_parsed(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'inventory.csv'
            a=history();a['a_won']='secret';b=history(season='2024',tourney_date='not a date',player_a_id='sealed');b['a_won']='NEVER_PARSE'
            pd.concat([a,b]).to_csv(path,index=False)
            loaded=load_inventory_metadata(path)
            self.assertEqual(len(loaded),1);self.assertNotIn('a_won',loaded)
            self.assertEqual(tuple(sorted(loaded.columns)),tuple(sorted(INVENTORY_COLUMNS)))
        q=targets();q['season']='2024'
        with self.assertRaises(ValueError):select_snapshots(q,[ledger()])


if __name__=='__main__':unittest.main()
