"""Hand arithmetic and adversarial checks of the independent feature oracle."""
import math
import unittest

import numpy as np
import pandas as pd

from scripts.audit_mcp_features_round14 import (
    COUNT_COLUMNS, EVEN_COLUMNS, ODD_DIRECTION, ODD_EXPOSURE,
    independent_features, independent_snapshot_choices,
)


def query(date='2020-01-22', a='a', b='b'):
    return pd.DataFrame([dict(match_id='q1',season=2020,tourney_date=date,
                              player_a_id=a,player_b_id=b)],index=[11])


def ledger():
    return [dict(snapshot_sha='old',snapshot_available_utc='2019-12-31T00:00:00Z',
                 author_date='2019-12-30T12:00:00Z',committer_date='2019-12-31T00:00:00Z')]


def chart(player='a',counts=(30,0,0,0,0,30),date='2018-01-03',snap='old',identity='c'):
    return dict(snapshot_sha=snap,chart_id=identity,chart_date=date,player_id=player,
                opponent_id='b' if player=='a' else 'a',**dict(zip(COUNT_COLUMNS,counts)))


def records():
    return pd.DataFrame([chart(),chart(player='b',counts=(0,30,0,0,30,0))])


class IndependentMCPFeatureTests(unittest.TestCase):
    def test_exact_half_life_and_three_category_prior_by_hand(self):
        row=independent_features(query(),records(),ledger()).iloc[0]
        self.assertAlmostEqual(row.mcp_deuce_wide_diff,1/3,places=14)
        self.assertAlmostEqual(row.mcp_deuce_t_diff,0.,places=14)
        self.assertAlmostEqual(row.mcp_ad_t_diff,1/3,places=14)
        self.assertAlmostEqual(row.mcp_direction_entropy_diff,0.,places=14)
        self.assertAlmostEqual(row.mcp_chart_weight_log_sum,2*math.log(1.5),places=14)
        self.assertEqual(row.mcp_both_available,1.)
        for column in ODD_EXPOSURE:self.assertEqual(row[column],0.)

    def test_no_history_and_before_first_snapshot_are_neutral(self):
        result=independent_features(query(a='unknown1',b='unknown2'),records(),ledger())
        np.testing.assert_array_equal(result.to_numpy(),np.zeros((1,14)))
        early=query('2010-01-22');early['season']=2010
        np.testing.assert_array_equal(independent_features(early,records(),ledger()),np.zeros((1,14)))

    def test_one_court_missing_and_zero_count_chart_exposure(self):
        frame=pd.DataFrame([chart(counts=(30,0,0,0,0,0),date='2019-12-31')])
        row=independent_features(query(),frame,ledger()).iloc[0]
        self.assertEqual(row.mcp_chart_count_log_diff,math.log(2))
        self.assertEqual(row.mcp_deuce_missing_diff,-1.)
        self.assertEqual(row.mcp_ad_missing_diff,0.)
        self.assertEqual(row.mcp_ad_t_diff,0.)
        self.assertEqual(row.mcp_both_available,0.)
        self.assertAlmostEqual(row.mcp_latest_chart_age_log_diff,math.log(2)-math.log(3651))
        zero=pd.DataFrame([chart(counts=(0,0,0,0,0,0),date='2019-12-31')])
        z=independent_features(query(),zero,ledger()).iloc[0]
        self.assertEqual(z.mcp_chart_count_log_diff,math.log(2))
        self.assertEqual(z.mcp_deuce_missing_diff,0.)
        self.assertEqual(z.mcp_direction_entropy_diff,0.)

    def test_cutoff_midnight_inclusion_and_future_measurements_unread(self):
        snapshots=[dict(snapshot_sha='old',snapshot_available_utc='2020-01-01T00:00:00Z')]
        frame=pd.DataFrame([chart(date='2020-01-01')])
        expected=independent_features(query(),frame,snapshots)
        row=expected.iloc[0]
        self.assertEqual(row.mcp_chart_weight_log_sum,math.log(2))
        self.assertAlmostEqual(row.mcp_deuce_wide_diff,2/3-1/3)
        later=chart(date='2020-01-02',identity='future',counts=('UNREADABLE',)*6)
        np.testing.assert_array_equal(expected,independent_features(query(),pd.concat([frame,pd.DataFrame([later])]),snapshots))
        later['snapshot_sha']='future';later['chart_date']='UNREADABLE_DATE'
        snapshots += [dict(snapshot_sha='future',snapshot_available_utc='2025-01-01T00:00:00Z')]
        np.testing.assert_array_equal(expected,independent_features(query(),pd.concat([frame,pd.DataFrame([later])]),snapshots))

    def test_max_git_time_and_declared_consistency_and_ties(self):
        old=ledger()[0];future=dict(old,snapshot_sha='next',author_date='2020-01-02T00:00:00Z',
                                   committer_date='2019-12-01T00:00:00Z',snapshot_available_utc='2020-01-02T00:00:00Z')
        self.assertEqual(independent_snapshot_choices(query(),[future,old]).snapshot_sha.iloc[0],'old')
        wrong=dict(future,snapshot_available_utc='2019-12-01T00:00:00Z')
        with self.assertRaises(ValueError):independent_snapshot_choices(query(),[old,wrong])
        with self.assertRaises(ValueError):independent_snapshot_choices(query(),[old,dict(old,snapshot_sha='same_time')])

    def test_future_revision_cannot_change_earlier_query(self):
        q=pd.concat([query(),query('2020-03-01').rename(index={11:12})]);q.loc[12,'match_id']='q2'
        snapshots=ledger()+[dict(snapshot_sha='new',snapshot_available_utc='2020-02-01T00:00:00Z')]
        frame=pd.concat([records(),records().assign(snapshot_sha='new')],ignore_index=True)
        original=independent_features(q,frame,snapshots)
        frame.loc[frame.snapshot_sha.eq('new'),'deuce_wide']=10000
        revised=independent_features(q,frame,snapshots)
        np.testing.assert_array_equal(original.loc[11],revised.loc[11])
        self.assertFalse(np.array_equal(original.loc[12],revised.loc[12]))

    def test_player_exchange_permutation_and_batching(self):
        q=pd.concat([query(),query('2020-03-01').rename(index={11:12})]);q.loc[12,'match_id']='q2'
        baseline=independent_features(q,records(),ledger())
        swapped=independent_features(q.rename(columns={'player_a_id':'player_b_id','player_b_id':'player_a_id'}),records(),ledger())
        odd=list(ODD_EXPOSURE+ODD_DIRECTION)
        np.testing.assert_array_equal(baseline[odd],-swapped[odd])
        np.testing.assert_array_equal(baseline[list(EVEN_COLUMNS)],swapped[list(EVEN_COLUMNS)])
        permuted=independent_features(q.iloc[::-1],records().iloc[::-1],ledger()).loc[q.index]
        np.testing.assert_array_equal(baseline,permuted)
        batch=pd.concat([independent_features(q.loc[[index]],records(),ledger()) for index in q.index])
        np.testing.assert_array_equal(baseline,batch)

    def test_qualified_record_contract_and_target_label_guards(self):
        for value in (-1,.5,np.nan):
            frame=records().astype({'deuce_wide':object});frame.loc[0,'deuce_wide']=value
            with self.subTest(value=value),self.assertRaises(ValueError):independent_features(query(),frame,ledger())
        with self.assertRaises(ValueError):independent_features(query(),pd.concat([records(),records().iloc[[0]]]),ledger())
        post=records();post.loc[0,'chart_date']='2020-01-01'
        with self.assertRaises(ValueError):independent_features(query(),post,ledger())
        q=query();q['a_won']=1
        with self.assertRaises(ValueError):independent_features(q,records(),ledger())
        for date,season in [('2024-01-01',2023),('2019-12-01',2020),('2024-01-22',2024)]:
            q=query(date);q['season']=season
            with self.subTest(date=date),self.assertRaises(ValueError):independent_features(q,records(),ledger())


if __name__=='__main__':unittest.main()
