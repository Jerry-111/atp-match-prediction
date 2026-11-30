"""Check delivered prediction IDs, the two frozen inference CLIs, annual and pooled scores."""
import argparse
import csv
import sys
from pathlib import Path
from math import isclose, fsum
import pandas as pd
import numpy as np

root = Path.cwd()
sys.path.insert(0, str(root))
from scripts.metrics import score_probabilities

parser = argparse.ArgumentParser()
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
out=args.out
p=pd.read_csv(out/'predictions.csv',float_precision='round_trip').set_index('match_id')
x=pd.read_csv(out/'final_features.csv',float_precision='round_trip').set_index('match_id')
r1=pd.read_csv(out/'cli_round1.csv',float_precision='round_trip').set_index('match_id')
r4=pd.read_csv('results/round4/inference_predictions.csv',float_precision='round_trip').set_index('match_id')
table=pd.read_csv(out/'test_results.csv',float_precision='round_trip').set_index(['period','model'])
assert len(x.columns)==259 and len(x)==len(p)==5088 and p.index.is_unique and p.index.equals(x.index)
assert p.index.equals(r1.index) and p.index.equals(r4.index)
cols={'lr_000':'lr_000_C0.1','Elo_K32':'raw_elo_k32_diff','lr_101':'lr_101_C0.01','lr_111':'lr_111_C0.1','R4':'add_age_spline_C0.01'}
maxerr=0.
for col,reference in cols.items():
    archived = r4 if col=='R4' else r1
    err=float(np.max(np.abs(archived[reference]-p[col])))
    assert err < 1e-10, (col,err)
    maxerr=max(err,maxerr)
inventory=pd.read_csv('data/processed/mens_singles_2006_2025.csv')
inventory=inventory[inventory.source.eq('tour') & inventory.season.isin((2024,2025))].copy()
inventory['match_id']=inventory.match_id.str.removeprefix('tour:')
assert set(p.index)==set(inventory.match_id) and inventory.a_won.isna().all()
truth={}
for year in (2024,2025):
    with open(f'data/raw/{year}.csv',newline='') as raw:
        for row in csv.DictReader(raw):
            key=f"{row['tourney_id']}:{int(row['match_num'])}"
            if key not in p.index:continue
            sorted_pair=tuple(sorted((row['winner_id'],row['loser_id'])))
            target=p.loc[key]
            assert sorted_pair==(target.player_a_id,target.player_b_id) and year==target.season and key not in truth
            truth[key]=int(row['winner_id']==sorted_pair[0])
assert set(truth)==set(p.index) and table.index.is_unique and len(table)==15
for period,frame in [('2024',p[p.season.eq(2024)]),('2025',p[p.season.eq(2025)]),('2024-2025',p)]:
    for model in cols:
        actual=score_probabilities(((k,truth[k]) for k in frame.index),frame[model].items())
        result=table.loc[(period,model)]
        baseline=table.loc[(period,'lr_000')]
        assert actual['correct']==result.correct and actual['matches']==result.matches
        for metric in ['accuracy','mean_log_loss']:
            assert isclose(actual[metric],result[metric],rel_tol=0,abs_tol=1e-14)
        assert isclose(100*(result.accuracy-baseline.accuracy),result.delta_accuracy_pp,abs_tol=1e-13)
        assert isclose(result.mean_log_loss-baseline.mean_log_loss,result.delta_mean_log_loss,abs_tol=1e-14)
for model in cols:
    annual=table.loc[(['2024','2025'],model),:]
    pooled=table.loc[('2024-2025',model)]
    assert annual.correct.sum()==pooled.correct and annual.matches.sum()==pooled.matches
    assert isclose(fsum(annual.mean_log_loss*annual.matches)/pooled.matches,pooled.mean_log_loss,abs_tol=1e-14)
audit=pd.read_csv(out/'history_cutoffs.csv',parse_dates=['tourney_date','cutoff','latest_included'])
days=pd.to_datetime(p.tourney_date).value_counts().sort_index()
assert len(audit)==len(days)==71 and (audit.latest_included<=audit.cutoff).all()
assert ((audit.tourney_date-audit.cutoff).dt.days==21).all()
assert audit.set_index('tourney_date').targets.sort_index().to_dict()==days.to_dict()
print(f'{len(p)} unique matches, {len(cols)} probability columns, {len(table)} score rows, {len(days)} cutoff dates. Max frozen-CLI probability difference {maxerr:.4g}.')
