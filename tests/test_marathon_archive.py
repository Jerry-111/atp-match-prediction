import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
import numpy as np
import pandas as pd
from scripts.link_marathon_archive import link, load_cache
from scripts.tennis_api_history import HistoryClient
from scripts.evaluate_marathon_archive import fit_correction,predict_correction


def fixture():
    targets=[]; source=[]
    for i,(rnd,srnd) in enumerate([('QF',9),('SF',10),('F',12)]):
        targets.append(dict(match_id=f'2022-event:{i}',season=2022,tourney_id='2022-event',
            tourney_date='2022-06-01',round=rnd,surface='Clay',player_a_id=f'a{i}',
            player_b_id=f'b{i}',player_a_name=f'Alpha {i}',player_b_name=f'Beta {i}'))
        source.append(dict(season=2022,source_match_key=f'{100+i}-{200+i}-1000-{srnd}',
            source_event_id=1000,source_round=srnd,source_date='2022-06-05',
            source_event_date='2022-06-01',source_event_name='Example',surface='Clay',
            source_id1=100+i,source_id2=200+i,name1=f'Alpha {i}',name2=f'Beta {i}',odds1=2.,odds2=3.))
    return pd.DataFrame(targets),pd.DataFrame(source)


class LinkTests(unittest.TestCase):
    def test_reverse_source_order_preserves_canonical_prices(self):
        t,s=fixture(); a,_=link(t,s)
        for i in s.index:
            for x,y in [('source_id1','source_id2'),('name1','name2'),('odds1','odds2')]:
                s.loc[i,[x,y]]=s.loc[i,[y,x]].to_numpy(copy=True)
        b,_=link(t,s)
        np.testing.assert_array_equal(a.marathon_logit_diff,b.marathon_logit_diff)
        self.assertTrue(a.marathon_available.all())

    def test_target_mirror_changes_sign(self):
        t,s=fixture(); a,_=link(t,s)
        for field in ('id','name'):
            t[[f'player_a_{field}',f'player_b_{field}']]=t[[f'player_b_{field}',f'player_a_{field}']].to_numpy(copy=True)
        b,_=link(t,s)
        np.testing.assert_allclose(a.marathon_logit_diff,-b.marathon_logit_diff)

    def test_wrong_round_court_date_or_ambiguous_event_is_rejected(self):
        for field,value in [('source_round',4),('surface','Grass'),('source_event_date','2022-07-01')]:
            with self.subTest(field=field):
                t,s=fixture();s[field]=value;out,_=link(t,s)
                self.assertFalse(out.marathon_available.any());self.assertEqual(len(out),3)
        t,s=fixture();other=s.copy();other.source_event_id=2000
        out,_=link(t,pd.concat([s,other]));self.assertFalse(out.marathon_available.any())

    def test_name_collision_rejected(self):
        t,s=fixture();t.loc[0,'player_a_name']='Alpha 1'
        out,_=link(t,s);self.assertFalse(out.marathon_available.any())

    def test_missing_invalid_odds_do_not_drop_targets_or_change_identity(self):
        t,s=fixture();s.loc[0,'odds1']=None;s.loc[1,'odds2']=1
        out,_=link(t,s)
        self.assertTrue(out.status.eq('linked').all());self.assertEqual(out.marathon_available.sum(),1)

    def test_future_targets_blocked(self):
        t,s=fixture();t.season=2024
        with self.assertRaises(ValueError):link(t,s)

    def test_inconsistent_early_round_offset_rejected(self):
        t,s=fixture();t['round']=['R32','R16','QF'];s.source_round=[4,6,9]
        out,_=link(t,s);self.assertFalse(out.marathon_available.any())

    def test_cache_hash_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'bad.json').write_text('{}')
            entry=dict(path='/tennis/v2/atp/results/2021-01-01/2021-12-31?filter=PlayerGroup%3Asingles%3BTourRank%3A2%2C3%2C4&pageNo=1',file='bad.json',sha256='wrong')
            (p/'requests.json').write_text(json.dumps([entry]))
            with self.assertRaisesRegex(ValueError,'hash'):load_cache(p)


class ClientTests(unittest.TestCase):
    def test_future_or_external_route_blocked_before_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=HistoryClient(tmp);c.opener=Mock()
            for route,params in [('/tennis/v2/atp/results/2024-01-01',{}),
                    ('https://example.org/',{}),('/tennis/v2/extend/api/historical-odds/history',{'year':2025})]:
                with self.assertRaises(ValueError):c.get(route,params)
            c.opener.open.assert_not_called()

    def test_budget_blocks_even_with_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=HistoryClient(tmp,max_requests=1);c.key='unused';c.opener=Mock();c.ledger=[{'remaining':20}]
            with self.assertRaisesRegex(RuntimeError,'budget'):c.get('/tennis/v2/atp/results/2021-01-01')
            c.opener.open.assert_not_called()


class CorrectionTests(unittest.TestCase):
    def frame(self):
        n=80;x=np.linspace(-2,2,n)
        return pd.DataFrame(dict(season=np.repeat(2021,n),both_books=np.arange(n)%3!=0,
            marathon_logit_diff=x,open_logit=x*.7,base=1/(1+np.exp(-x*.5)),a_won=(np.arange(n)%4!=0).astype(int)))

    def test_symmetric_fit_missing_fallback_and_json_reload(self):
        train=self.frame();model=fit_correction(train,2022);test=train.copy();test.season=2022
        p=predict_correction(test,model)
        np.testing.assert_array_equal(p[~test.both_books],test.loc[~test.both_books,'base'])
        np.testing.assert_array_equal(p,predict_correction(test,json.loads(json.dumps(model))))
        mirror=train.copy();mirror.base=1-train.base;mirror.a_won=1-train.a_won
        mirror.marathon_logit_diff=-train.marathon_logit_diff;mirror.open_logit=-train.open_logit
        reflected=fit_correction(mirror,2022);mirror.season=2022
        np.testing.assert_allclose(p,1-predict_correction(mirror,reflected),atol=1e-12)

    def test_no_future_or_same_year_training(self):
        f=self.frame();f.season=2022
        with self.assertRaises(ValueError):fit_correction(f,2022)
        with self.assertRaises(ValueError):fit_correction(f,2024)


if __name__=='__main__':unittest.main()
