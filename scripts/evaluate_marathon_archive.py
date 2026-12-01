"""Frozen, asynchronous-prematch diagnostic; never an opening-time claim."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scripts.link_marathon_archive import ROOT, OUT, CACHE
from scripts.metrics import score_probabilities
from scripts.train_market_residual_round8 import offset_objective

BASE = 'history_linear_C0.03_alpha1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit_correction(frame, evaluation_year):
    if evaluation_year not in (2022,2023) or not frame.season.lt(evaluation_year).all() or not frame.season.isin((2021,2022)).all():
        raise ValueError('Strict forward development-only fitting required')
    f=frame[frame.both_books]
    if f.empty or not f.a_won.isin((0,1)).all():
        raise ValueError('Covered binary training rows required')
    delta=f.marathon_logit_diff.to_numpy()-f.open_logit.to_numpy()
    scale=max(float(np.sqrt(np.mean(delta**2))),1e-10)
    design=np.clip(delta/scale,-8,8)[:,None]
    result=minimize(offset_objective,np.zeros(1),args=(design,f.a_won.to_numpy(),logit(f.base.to_numpy()),.03),
                    method='L-BFGS-B',jac=True,options=dict(maxiter=1000,ftol=1e-12,gtol=1e-7))
    if not result.success:
        raise ValueError('Correction optimization failed')
    return dict(beta=float(result.x[0]),scale=scale,C=.03,train_rows=len(f),
                train_seasons=sorted(map(int,f.season.unique())),evaluation_year=evaluation_year)


def predict_correction(frame, model):
    if not frame.season.eq(model['evaluation_year']).all():
        raise ValueError('Frozen model used outside its evaluation year')
    delta=frame.marathon_logit_diff.to_numpy()-frame.open_logit.to_numpy()
    p=expit(logit(frame.base.to_numpy())+model['beta']*np.clip(delta/model['scale'],-8,8))
    return np.where(frame.both_books,p,frame.base.to_numpy())


def spotcheck(linked):
    ledger=json.loads((CACHE/'requests.json').read_text()); checks=[]
    for entry in ledger:
        if '/matches/' not in entry['path']:
            continue
        file=CACHE/entry['file']
        if sha(file)!=entry['sha256']:
            raise ValueError('Odds check hash mismatch')
        key=entry['path'].split('/')[-2]
        target=linked[linked.source_match_key.eq(key)]
        if len(target)!=1:
            raise ValueError('Spotcheck identity mismatch')
        r=target.iloc[0]; odds=json.loads(file.read_text())['odds']
        quotes=[q for q in odds if q['bookmaker']=='Marathonbet']
        if len(quotes)!=1:
            raise ValueError('Spotcheck bookmaker ambiguity')
        q=quotes[0]; prices={int(q['id1_o']):q['k1'],int(q['id2_o']):q['k2']}
        if [int(q['id_t_o']),int(q['id_r_o'])] != list(map(int,key.split('-')[-2:])):
            raise ValueError('Spotcheck event/round mismatch')
        if set(prices)!={int(r.source_a_id),int(r.source_b_id)} or not np.allclose(
                [prices[int(r.source_a_id)],prices[int(r.source_b_id)]],
                [r.marathon_odds_a,r.marathon_odds_b],atol=0,rtol=0):
            raise ValueError('Spotcheck orientation/price mismatch')
        checks.append(dict(match_id=r.match_id,source_match_key=key,verified=True,sha256=entry['sha256']))
    if len(checks)<2:
        raise ValueError('Two independent endpoint checks required')
    return checks


def run():
    protocol=OUT/'protocol.json'
    spec=json.loads(protocol.read_text())
    linked=pd.read_csv(OUT/'linked_matches.csv')
    checks=spotcheck(linked)
    source_files=[protocol,OUT/'linked_matches.csv',OUT/'linkage_audit.json']
    market_file=ROOT/'results/round5/market/linked_matches.csv'
    market=pd.read_csv(market_file,usecols=['match_id','opening_odds_a','opening_odds_b','opening_available'])
    market['open_logit']=np.log(market.opening_odds_b/market.opening_odds_a)
    market['open_logit']=market.open_logit.fillna(0)
    frames=[]
    for filename in ('oof_predictions.csv','validation_predictions.csv'):
        folder=ROOT/'results/round8/market_residual'
        opening=folder/'opening'/filename; latest=folder/'latest'/filename
        a=pd.read_csv(opening,usecols=['match_id','season','a_won','raw_market',BASE]).rename(
            columns={'raw_market':'pinnacle_opening',BASE:'base'})
        b=pd.read_csv(latest,usecols=['match_id','raw_market']).rename(columns={'raw_market':'pinnacle_latest'})
        frames.append(a.merge(b,on='match_id',validate='one_to_one'))
        source_files.extend([opening,latest])
    frame=pd.concat(frames,ignore_index=True).merge(linked,on=['match_id','season'],validate='one_to_one')
    frame=frame.merge(market,on='match_id',validate='one_to_one')
    if frame.groupby('season').size().to_dict()!={2021:911,2022:2528,2023:2588}:
        raise ValueError('Saved forward prediction cohort mismatch')
    frame['both_books']=frame.opening_available.eq(1)&frame.marathon_available.eq(True)
    frame['marathon_archive']=np.where(frame.marathon_available,expit(frame.marathon_logit_diff),frame.pinnacle_opening)
    frame['equal_consensus']=np.where(frame.both_books,.5*(frame.pinnacle_opening+frame.marathon_archive),frame.pinnacle_opening)
    models={}; outputs=[]; scores=[]; paired=[]
    columns=['pinnacle_opening','pinnacle_latest','marathon_archive','equal_consensus','base','archive_correction']
    for year,n in ((2022,2528),(2023,2588)):
        train=frame[frame.season<year]; test=frame[frame.season==year].copy()
        model=fit_correction(train,year); models[str(year)]=model
        test['archive_correction']=predict_correction(test,model)
        assert len(test)==n
        assert np.array_equal(test.loc[~test.both_books,'archive_correction'],test.loc[~test.both_books,'base'])
        assert np.array_equal(test.loc[~test.both_books,'equal_consensus'],test.loc[~test.both_books,'pinnacle_opening'])
        for subset,group in [('full',test),('both_books',test[test.both_books])]:
            for col in columns:
                score=score_probabilities(group[['match_id','a_won']].itertuples(index=False,name=None),
                                          group[['match_id',col]].itertuples(index=False,name=None))
                score.update(season=year,subset=subset,model=col,brier=float(np.mean((group[col]-group.a_won)**2)))
                scores.append(score)
        for candidate,control in [('equal_consensus','pinnacle_opening'),('archive_correction','base')]:
            good=(test[candidate]>=.5)==test.a_won; old=(test[control]>=.5)==test.a_won
            paired.append(dict(season=year,candidate=candidate,control=control,
                               gains=int((good&~old).sum()),losses=int((~good&old).sum())))
        outputs.append(test[['match_id','season','a_won','both_books',*columns]])
    (OUT/'models.json').write_text(json.dumps(models,indent=2)+'\n')
    reloaded=json.loads((OUT/'models.json').read_text())
    for year in (2022,2023):
        f=frame[frame.season==year]
        assert np.array_equal(predict_correction(f,models[str(year)]),predict_correction(f,reloaded[str(year)]))
    pd.concat(outputs).to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(scores).to_csv(OUT/'metrics.csv',index=False)
    source_files.append(market_file)
    report=dict(protocol=spec,source_hashes={str(f.relative_to(ROOT)):sha(f) for f in source_files},
        endpoint_checks=checks,paired=paired,models=models,fit_count=2,final_holdout_opened=False,
        exact_missing_fallback=True,exact_model_reload=True)
    (OUT/'evaluation_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(pd.DataFrame(scores).query("subset == 'full'")[['season','model','matches','correct','accuracy','mean_log_loss']].to_string(index=False))


if __name__=='__main__':
    run()
