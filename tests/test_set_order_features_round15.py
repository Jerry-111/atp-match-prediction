import math
import unittest
from datetime import date,timedelta

import numpy as np
import pandas as pd

from scripts.set_order_source_round15 import _paired_records,parse_complete_sets,RECORD_COLUMNS
from scripts.set_order_features_round15 import (
    CONTROL_ODD,REAL_ODD,PSEUDO_ODD,FEATURE_NAMES,build_set_order_features,
)


def query():
    return pd.DataFrame([dict(match_id='2020-1:1',season=2020,tourney_date='2020-01-22',
                              player_a_id='A',player_b_id='B')],index=[41])


def history(day=date(2018,1,3)):
    return pd.DataFrame(_paired_records(day,'tour:2018-1:1','Hard','A','B',*parse_complete_sets('4-6 6-3 6-2',3)),columns=RECORD_COLUMNS)


class SetOrderFeatureTests(unittest.TestCase):
    def test_fixed_schema_and_manual_half_life(self):
        self.assertEqual((len(CONTROL_ODD),len(REAL_ODD),len(PSEUDO_ODD),len(FEATURE_NAMES)),(18,2,2,22))
        r=build_set_order_features(query(),history()).iloc[0]
        # One LWW/WLL history, exactly728d old: each record weight .5.
        self.assertAlmostEqual(r.setorder_bo3_3_win_log_diff,math.log(1.5))
        self.assertAlmostEqual(r.setorder_bo3_3_loss_log_diff,-math.log(1.5))
        self.assertAlmostEqual(r.setorder_set_rate_diff,.5/21.5)
        self.assertAlmostEqual(r.setorder_match_rate_diff,.5/10.5)
        self.assertAlmostEqual(r.setorder_real_after_win_diff,.25/20.5)
        self.assertAlmostEqual(r.setorder_real_after_loss_diff,.25/20.5)
        self.assertEqual(r.setorder_parsed_log_diff,0.)

    def test_empty_uniform_and_all_unparsed_profiles(self):
        empty=history().iloc[:0]
        np.testing.assert_array_equal(build_set_order_features(query(),empty),np.zeros((1,22)))
        rows=_paired_records(date(2019,1,1),'tour:2019-1:1','Hard','A','C',0,(),(),'unsupported')
        r=build_set_order_features(query(),pd.DataFrame(rows)).iloc[0]
        self.assertGreater(r.setorder_unparsed_log_diff,0.)
        self.assertEqual(r.setorder_parsed_log_diff,0.)
        self.assertTrue(all(r[c]==0 for c in REAL_ODD+PSEUDO_ODD))

    def test_exact_window_and_cutoff_future_poison(self):
        cutoff=date(2020,1,1);q=query();boundary=history(cutoff-timedelta(days=1460))
        r=build_set_order_features(q,boundary)
        self.assertNotEqual(r.iloc[0].setorder_bo3_3_win_log_diff,0.)
        outside=history(cutoff-timedelta(days=1461))
        np.testing.assert_array_equal(build_set_order_features(q,outside),np.zeros((1,22)))
        future=history(cutoff+timedelta(days=1)).astype(object)
        future['source_id']='future'
        for c in ('sets_won','actual_ww','expected_lw'):future[c]='UNREADABLE'
        np.testing.assert_array_equal(r,build_set_order_features(q,pd.concat([boundary,future])))
        at=build_set_order_features(q,history(cutoff))
        self.assertAlmostEqual(at.iloc[0].setorder_bo3_3_win_log_diff,math.log(2))

    def test_a_b_swap_query_order_history_order_and_batching(self):
        q=query();q2=query().rename(index={41:11});q2['match_id']='2020-2:1';q2['tourney_date']='2020-02-22'
        q=pd.concat([q,q2]);h=history()
        before=build_set_order_features(q,h)
        reversed_q=q.rename(columns={'player_a_id':'player_b_id','player_b_id':'player_a_id'})
        np.testing.assert_array_equal(before,-build_set_order_features(reversed_q,h))
        np.testing.assert_array_equal(before,build_set_order_features(q.iloc[::-1],h.iloc[::-1]).loc[q.index])
        batches=pd.concat([build_set_order_features(q.loc[[i]],h) for i in q.index])
        np.testing.assert_array_equal(before,batches)

    def test_controls_unchanged_when_real_and_pseudo_paths_exchange(self):
        h=history();swapped=h.copy()
        for real,pseudo in (('actual_ww','pseudo_ww'),('actual_lw','pseudo_lw')):
            swapped[real]=h[pseudo];swapped[pseudo]=h[real]
        before=build_set_order_features(query(),h);after=build_set_order_features(query(),swapped)
        np.testing.assert_array_equal(before[list(CONTROL_ODD)],after[list(CONTROL_ODD)])
        np.testing.assert_array_equal(before[list(REAL_ODD)].to_numpy(),after[list(PSEUDO_ODD)].to_numpy())


if __name__=='__main__':unittest.main()
