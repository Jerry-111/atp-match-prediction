"""Pure T-21 historical set-path features; no raw file or label access.

The two real and two pseudo contrasts are centered on the exact uniform
prefix-permutation expectation. They encode history, not causal momentum.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.set_order_source_round15 import ROOT,OUT,query_metadata,sha256

HALF_LIFE_DAYS=728.
WINDOW_DAYS=1460
CATEGORIES=((3,2),(3,3),(5,3),(5,4),(5,5))
CONTROL_ODD=tuple(f'setorder_bo{bo}_{length}_{outcome}_log_diff'
                  for bo,length in CATEGORIES for outcome in ('win','loss'))+(
    'setorder_unparsed_log_diff','setorder_parsed_log_diff','setorder_set_rate_diff',
    'setorder_match_rate_diff','setorder_expected_after_win_diff','setorder_expected_after_loss_diff',
    'setorder_prev_win_log_diff','setorder_prev_loss_log_diff')
REAL_ODD=('setorder_real_after_win_diff','setorder_real_after_loss_diff')
PSEUDO_ODD=('setorder_pseudo_after_win_diff','setorder_pseudo_after_loss_diff')
FEATURE_NAMES=CONTROL_ODD+REAL_ODD+PSEUDO_ODD
NUMERIC=('best_of','n_sets','parsed','sets_won','match_won','prev_win','prev_loss',
         'actual_ww','actual_lw','expected_ww','expected_lw','pseudo_ww','pseudo_lw')


def _history_groups(history,maximum):
    required=('date','source_id','player_id','opponent_id')+NUMERIC
    if (not isinstance(history,pd.DataFrame) or history.columns.duplicated().any()
        or not set(required).issubset(history)):
        raise ValueError('Qualified set-history schema required')
    # Row index has no source semantics; only source_id/player_id identifies rows.
    history=history.reset_index(drop=True)
    # Read temporal metadata first; future measurement payloads remain unread.
    dates=pd.to_datetime(history.date,errors='raise')
    if dates.isna().any() or dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
        raise ValueError('Whole historical calendar dates required')
    selected=history.loc[dates.le(pd.Timestamp(maximum)),list(required)].copy()
    selected['date']=dates.loc[selected.index]
    if selected.empty:return {}
    for name in ('source_id','player_id','opponent_id'):
        if selected[name].isna().any() or selected[name].astype(str).str.strip().isin(('','nan','None')).any():
            raise ValueError('Missing history identity')
        selected[name]=selected[name].astype(str)
    if (selected.duplicated(['source_id','player_id']).any() or
        selected.player_id.eq(selected.opponent_id).any()):raise ValueError('Duplicate history player or self-match')
    values=selected.loc[:,NUMERIC].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values<0).any():raise ValueError('Finite nonnegative historical measurements required')
    for name in NUMERIC:selected[name]=selected[name].astype(float)
    if not selected.parsed.isin((0,1)).all() or not selected.match_won.isin((0,1)).all():raise ValueError('Binary history flags required')
    parsed=selected.loc[selected.parsed.eq(1)]
    for r in parsed.itertuples():
        if ((int(r.best_of),int(r.n_sets)) not in CATEGORIES or r.best_of!=int(r.best_of) or r.n_sets!=int(r.n_sets)
            or r.sets_won!=int(r.sets_won) or r.prev_win+r.prev_loss!=r.n_sets-1
            or r.prev_win!=r.sets_won-r.match_won
            or r.actual_ww>r.prev_win or r.actual_lw>r.prev_loss
            or r.pseudo_ww>r.prev_win or r.pseudo_lw>r.prev_loss
            or r.expected_ww>r.prev_win or r.expected_lw>r.prev_loss):
            raise ValueError('Inconsistent qualified set-history counts')
    return {key:group.sort_values(['date','source_id']) for key,group in selected.groupby('player_id',sort=False)}


def _profile(frame,cutoff):
    # Missing prior-only profile: expected transition and set/match rates are .5.
    if frame is None:
        return np.array([0.]*12+[.5,.5,.5,.5,0.,0.,0.,0.,0.,0.])
    low=cutoff-timedelta(days=WINDOW_DAYS)
    part=frame.loc[frame.date.ge(pd.Timestamp(low)) & frame.date.le(pd.Timestamp(cutoff))]
    if part.empty:return _profile(None,cutoff)
    weights=np.exp2(-(pd.Timestamp(cutoff)-part.date).dt.days.to_numpy(dtype=float)/HALF_LIFE_DAYS)
    parsed=part.parsed.to_numpy(dtype=bool);valid=part.loc[parsed];w=weights[parsed]
    values=[]
    for bo,length in CATEGORIES:
        for won in (1,0):
            mask=(valid.best_of.eq(bo)&valid.n_sets.eq(length)&valid.match_won.eq(won)).to_numpy()
            values.append(np.log1p(w[mask].sum()))
    n=w.sum();unparsed=weights[~parsed].sum()
    sums={name:float(np.dot(w,valid[name].to_numpy(dtype=float))) for name in NUMERIC if name not in ('parsed','best_of')}
    values.extend([np.log1p(unparsed),np.log1p(n),
                   (sums['sets_won']+10.)/(sums['n_sets']+20.),
                   (sums['match_won']+5.)/(n+10.),
                   (sums['expected_ww']+10.)/(sums['prev_win']+20.),
                   (sums['expected_lw']+10.)/(sums['prev_loss']+20.),
                   np.log1p(sums['prev_win']),np.log1p(sums['prev_loss'])])
    values.extend([float(np.dot(w,(valid[name]-valid[expectation]).to_numpy(dtype=float)))/(20.+sums[opportunity])
                   for name,expectation,opportunity in (
                       ('actual_ww','expected_ww','prev_win'),('actual_lw','expected_lw','prev_loss'),
                       ('pseudo_ww','expected_ww','prev_win'),('pseudo_lw','expected_lw','prev_loss'))])
    return np.array(values,dtype=float)


def build_set_order_features(targets,history):
    """Return18 common+2 real+2 pseudo odd columns in original query order."""
    queries=query_metadata(targets);groups=_history_groups(history,max(queries.cutoff))
    cache={};rows=[]
    for q in queries.to_dict('records'):
        pair=[]
        for column in ('player_a_id','player_b_id'):
            player=str(q[column]);key=(player,q['cutoff'])
            if key not in cache:cache[key]=_profile(groups.get(player),q['cutoff'])
            pair.append(cache[key])
        rows.append(pair[0]-pair[1])
    result=pd.DataFrame(rows,index=targets.index,columns=FEATURE_NAMES,dtype=float)
    if not np.isfinite(result.to_numpy()).all():raise ValueError('Nonfinite set-order input')
    result.attrs.update(version='set-order-uniform-prefix-v1',history_lag_days=21,
                        window_days=WINDOW_DAYS,half_life_days=HALF_LIFE_DAYS,
                        transition_prior_total=20.,set_prior_total=20.,match_prior_total=10.,
                        odd_columns=list(FEATURE_NAMES),even_columns=[],models_fitted=0,
                        final_test_evaluated=False,permutation_seed_salt='158',
                        interpretation='Past set-result path including first-set recovery patterns; not causal momentum')
    return result


def main(output=OUT):
    output=Path(output);target_path=ROOT/'results/round3/development_targets.csv';source_path=output/'source_records.csv.gz'
    targets=pd.read_csv(target_path,usecols=['match_id','season','tourney_date','player_a_id','player_b_id'])
    history=pd.read_csv(source_path,keep_default_na=False,dtype={'player_id':str,'opponent_id':str})
    features=build_set_order_features(targets,history)
    path=output/'feature_smoke.npz'
    np.savez_compressed(path,match_id=targets.match_id.to_numpy(dtype=str),columns=np.array(FEATURE_NAMES),values=features.to_numpy())
    info={'status':'source_only_feature_smoke','shape':list(features.shape),'finite':True,'models_fitted':0,
          'feature_metadata':features.attrs,'feature_sha256':sha256(path),
          'source_records_sha256':sha256(source_path),'feature_code_sha256':sha256(__file__),
          'source_code_sha256':sha256(ROOT/'scripts/set_order_source_round15.py'),'target_metadata_sha256':sha256(target_path),
          'final_test_evaluated':False}
    (output/'feature_smoke.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(info,indent=2))
    return features


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=OUT)
    main(parser.parse_args().output)
