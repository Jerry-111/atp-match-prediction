import itertools
import json
import unittest
from datetime import date

import numpy as np
import pandas as pd

from scripts.set_order_source_round15 import (
    _paired_records,load_set_order_history,parse_complete_sets,prefix_permutation,
    query_metadata,source_coverage,transition_counts,
)


def queries():
    return pd.DataFrame([dict(match_id='2018-9:1',season=2018,tourney_date='2018-08-22',player_a_id='A',player_b_id='B')],index=[7])


def inventory(day='20180801',key='2018-1',won=1):
    return pd.DataFrame([dict(match_id='tour:'+key+':1',source='tour',season=2018,
                             tourney_id=key,tourney_date=day,round='F',surface='Hard',
                             player_a_id='A',player_b_id='B',a_won=won)])


def raw(day='20180801',key='2018-1',score='4-6 6-3 6-2'):
    return dict(tourney_id=key,match_num='1',tourney_date=day,round='F',surface='Hard',
                winner_id='A',loser_id='B',best_of='3',score=score)


class NoRead(dict):
    def __getitem__(self,key):raise AssertionError('Prohibited raw payload accessed: '+key)


class SetOrderSourceTests(unittest.TestCase):
    def test_complete_score_and_annotated_tiebreaks(self):
        bo,games,seq=parse_complete_sets('6-7(4) 6-3 7-6(12)',3)
        self.assertEqual((bo,games,seq),(3,((6,7),(6,3),(7,6)),(0,1,1)))
        self.assertEqual(parse_complete_sets('6-4 3-6 13-12(3)',3)[2],(1,0,1))
        self.assertEqual(parse_complete_sets('6-4 3-6 70-68',3)[2],(1,0,1))
        for score in ('6-4(3) 6-3','6-3 RET','6-3 5-4','6-3 6-2 0-6','3-6 4-6','[10-8]','6-4 6-4 6-4'):
            with self.subTest(score=score),self.assertRaises(ValueError):parse_complete_sets(score,3)

    def test_exact_expected_counts_all_26_legal_paths(self):
        examined=0
        for bo in (3,5):
            needed=bo//2+1
            for n in range(needed,bo+1):
                for prefix in itertools.product((0,1),repeat=n-1):
                    seq=prefix+(1,)
                    if sum(seq)!=needed:continue
                    for own in (seq,tuple(1-x for x in seq)):
                        actual=transition_counts(own)
                        permutations=set(itertools.permutations(own[:-1]));values=[]
                        for perm in permutations:
                            path=perm+(own[-1],)
                            values.append((sum(a==b==1 for a,b in zip(path,path[1:])),
                                           sum(a==0 and b==1 for a,b in zip(path,path[1:]))))
                        self.assertAlmostEqual(actual['expected_ww'],sum(v[0] for v in values)/len(values),places=14)
                        self.assertAlmostEqual(actual['expected_lw'],sum(v[1] for v in values)/len(values),places=14)
                        residual=actual['actual_ww']+actual['actual_lw']-actual['expected_ww']-actual['expected_lw']
                        self.assertAlmostEqual(residual,sum(own[:-1])/len(own[:-1])-own[0],places=14)
                        examined+=1
        self.assertEqual(examined,26)

    def test_three_set_degeneracy_is_explicit(self):
        expected={(0,1,1):(.5,0),(1,0,1):(-.5,0),(1,0,0):(0,-.5),(0,1,0):(0,.5)}
        for seq,wanted in expected.items():
            counts=transition_counts(seq)
            self.assertEqual((counts['actual_ww']-counts['expected_ww'],counts['actual_lw']-counts['expected_lw']),wanted)

    def test_hash_permutation_mirror_and_game_multiset_terminal(self):
        bo,games,seq=parse_complete_sets('4-6 7-6(3) 3-6 6-4 6-2',5)
        rows=_paired_records(date(2018,8,1),'tour:2018-1:1','Hard','A','B',bo,games,seq)
        a,b=rows
        self.assertEqual(a['prefix_permutation_json'],b['prefix_permutation_json'])
        self.assertEqual(a['pseudo_set_sequence'].translate(str.maketrans('WL','LW')),b['pseudo_set_sequence'])
        for row in rows:
            original=json.loads(row['games_json']);pseudo=json.loads(row['pseudo_games_json'])
            self.assertEqual(sorted(original),sorted(pseudo));self.assertEqual(original[-1],pseudo[-1])
        self.assertEqual(prefix_permutation('tour:2018-1:1',5),prefix_permutation('tour:2018-1:1',5))
        # Both independently owned residuals are required, not simple negation.
        c=_paired_records(date(2018,8,1),'tour:2018-1:1','Hard','A','B',*parse_complete_sets('4-6 6-3 6-2',3))
        self.assertEqual(c[0]['actual_ww']-c[0]['expected_ww'],.5)
        self.assertEqual(c[1]['actual_ww']-c[1]['expected_ww'],0.)

    def test_cutoff_before_label_score_or_sealed_payload_read(self):
        early=inventory();late=inventory('20180802','2018-2',won='UNREADABLE_LABEL')
        inv=pd.concat([early,late],ignore_index=True)
        late_raw={'tourney_id':'2018-2','match_num':'1'}
        h,audit=load_set_order_history(queries(),inv,raw_rows=[(2024,NoRead()),(2018,late_raw),(2018,raw())])
        self.assertEqual(len(h),2);self.assertEqual(audit['eligible_history_matches'],1)
        self.assertEqual(h.set_sequence.tolist(),['LWW','WLL'])
        cov=source_coverage(queries(),h)
        self.assertEqual(cov.parsed_a.iloc[0],1);self.assertEqual(cov.variable_prefix_b.iloc[0],1)

    def test_unparsed_is_retained_but_identity_mismatch_is_error(self):
        h,audit=load_set_order_history(queries(),inventory(),raw_rows=[(2018,raw(score='6-4(3) 6-3'))])
        self.assertEqual(h.parsed.sum(),0);self.assertEqual(audit['unparsed_history_matches'],1)
        self.assertEqual(source_coverage(queries(),h).unparsed_a.iloc[0],1)
        bad=raw();bad['winner_id']='B';bad['loser_id']='A'
        with self.assertRaises(ValueError):load_set_order_history(queries(),inventory(),raw_rows=[(2018,bad)])
        with self.assertRaises(ValueError):load_set_order_history(queries(),inventory(),raw_rows=[])
        with self.assertRaises(ValueError):load_set_order_history(queries(),inventory(),raw_rows=[(2018,raw()),(2018,raw())])

    def test_target_contract(self):
        q=queries();q['a_won']=1
        with self.assertRaises(ValueError):query_metadata(q)
        for season,day in ((2024,'2024-01-01'),(2018.5,'2018-08-22'),(2018,'2018-08-22T12:00:00')):
            q=queries();q['season']=season;q['tourney_date']=day
            with self.subTest(season=season,day=day),self.assertRaises(ValueError):query_metadata(q)


if __name__=='__main__':unittest.main()
