"""Two fixed same-capacity historical Elo ordering models on full cohorts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.advanced_features import elo_probability
from scripts.metrics import score_probabilities
from scripts.residual_state_round12 import fit_shared_control
from scripts.round_order_features_round13 import (
    build_round_order_features, replace_round_order_inputs, load_tour_history,
)
from scripts.train_models import ROOT, FOLDS, sha256, temporal_masks, mean_loss, cluster_interval
from scripts.train_round5 import REFERENCE, accuracy_interval
from scripts.train_residual_state_round12 import BASE, load_inputs, check_control, correct, dump_json

MODES = ('old_date_batch', 'safe_event_round_batch')
CANDIDATES = (*MODES, REFERENCE)
PROTOCOL = ROOT / 'docs/research/round13_ordering_protocol.md'


def select_single(y, predictions, mask):
    y, mask = np.asarray(y), np.asarray(mask, dtype=bool)
    if (y.ndim != 1 or mask.shape != y.shape or not mask.any()
            or not np.isin(y, [0, 1]).all() or set(predictions) != set(CANDIDATES)):
        raise ValueError('Three exact candidates and aligned binary selection rows required')
    values = {name: np.asarray(p) for name,p in predictions.items()}
    if any(p.shape != y.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)) for p in values.values()):
        raise ValueError('Invalid selection probability')
    losses = {n:mean_loss(y[mask],p[mask]) for n,p in values.items()}
    counts = {n:correct(y[mask],p[mask]) for n,p in values.items()}
    limit = losses[REFERENCE]+.005
    eligible = sorted(n for n in values if losses[n]<=limit)
    choice = min(eligible,key=lambda n:(-counts[n],losses[n],n))
    return dict(choice=choice,correct=counts[choice],selection_rows=int(mask.sum()),
                accuracy=counts[choice]/int(mask.sum()),mean_log_loss=losses[choice],
                loss_limit=limit,eligible_models=eligible,mixture_search=False)


def choose_procedure(y, predictions, seasons):
    y, seasons = np.asarray(y), np.asarray(seasons)
    if seasons.shape != y.shape or set(np.unique(seasons)) != set(FOLDS):
        raise ValueError('Exactly2020--2022 forward predictions required')
    if any(int(np.count_nonzero(seasons==year))!=count for year,count in
           {2020:1214,2021:2388,2022:2528}.items()):
        raise ValueError('All three original full forward cohorts are required')
    early = select_single(y,predictions,np.isin(seasons,[2020,2021]))
    held = seasons==2022
    if int(held.sum()) != 2528:
        raise ValueError('Full2,528-row2022 gate required')
    ref = np.asarray(predictions[REFERENCE])[held]
    p = np.asarray(predictions[early['choice']])[held]
    gain = correct(y[held],p)-correct(y[held],ref)
    before,after = mean_loss(y[held],ref),mean_loss(y[held],p)
    passed = gain>=13 and after<=before+.005
    return dict(procedure='adopt_accuracy_model' if passed else 'retain_round4',
        early_selection=early,gate_season=2022,gate_rows=2528,
        reference_correct=correct(y[held],ref),candidate_correct=correct(y[held],p),
        net_correct=gain,required_net_correct=13,reference_log_loss=before,
        candidate_log_loss=after,allowed_loss_increase=.005)


def predict_round_order(bundle, original, reordered):
    """Inference only on two aligned matrices with the frozen input schema."""
    if original.empty or not original.index.equals(reordered.index):
        raise ValueError('Aligned nonempty paired inputs required')
    columns = bundle['feature_names']
    values = {}
    for mode,x in zip(MODES,(original,reordered)):
        if x.columns.duplicated().any() or not set(columns).issubset(x):
            raise ValueError('Complete unique frozen input fields required')
        x = x[columns].astype(float)
        if not np.isfinite(x.to_numpy()).all():
            raise ValueError('Finite model inputs required')
        values[mode] = bundle['models'][mode].predict_proba(x)
        values['raw_k32_'+mode] = np.array([elo_probability(v) for v in x.elo_k32_diff])
    if any(np.asarray(p).shape!=(len(original),) or not np.isfinite(p).all()
           or np.any((p<0)|(p>1)) for p in values.values()):
        raise ValueError('Invalid saved forecast')
    return pd.DataFrame(values,index=original.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/round13/ordering')
    parser.add_argument('--approved-protocol-sha256')
    parser.add_argument('--predict-features',type=Path)
    parser.add_argument('--predict-round-features',type=Path)
    args = parser.parse_args(); out=args.output
    if bool(args.predict_features) != bool(args.predict_round_features):
        parser.error('Both original and round-order feature files required')
    if args.predict_features:
        if args.predict_round_features is None:
            parser.error('Both original and round-order feature files required')
        old,new = pd.read_csv(args.predict_features),pd.read_csv(args.predict_round_features)
        if ('match_id' not in old or 'match_id' not in new or old.match_id.duplicated().any()
                or not old.match_id.equals(new.match_id)):
            parser.error('Both files must contain identical unique match IDs in the same order')
        p=predict_round_order(joblib.load(out/'frozen_models.joblib'),old,new)
        p.insert(0,'match_id',old.match_id.to_numpy())
        p.to_csv(out/'inference_predictions.csv',index=False)
        return
    if not args.approved_protocol_sha256 or sha256(PROTOCOL)!=args.approved_protocol_sha256:
        parser.error('Exact reviewed protocol SHA256 required before fitting')
    if out.exists() and any(out.iterdir()):
        parser.error('Use a new empty output directory; preserve frozen runs')
    rows,base,spec,old_oof,old_valid,source_hashes,target_sha=load_inputs()
    inventory_file=ROOT/'data/processed/mens_singles_2006_2025.csv'
    prior_registry=json.loads((ROOT/'results/round5/search_registry.json').read_text())
    if sha256(inventory_file)!=prior_registry['inventory_sha256']:
        raise ValueError('Pinned history inventory changed')
    inventory=load_tour_history(inventory_file)
    if len(inventory)!=44164:
        raise ValueError('Unchanged44,164-row Tour history required')
    targets=rows.drop(columns='a_won')
    old_advanced=build_round_order_features(targets,inventory,mode=MODES[0])
    new_advanced=build_round_order_features(targets,inventory,mode=MODES[1])
    reordered=replace_round_order_inputs(base,old_advanced,new_advanced)
    matrices={MODES[0]:base.copy(),MODES[1]:reordered}
    changed=[c for c in base if not np.array_equal(base[c].to_numpy(),reordered[c].to_numpy())]
    replacements=[c for c in old_advanced if 'elo_' in c or c.endswith('_residual_diff')]+['format_elo_diff']
    if len(replacements)!=21 or not set(changed).issubset(replacements):
        raise ValueError('Expected exactly21 permitted replacement fields')
    if not np.array_equal(base.drop(columns=replacements).to_numpy(),reordered.drop(columns=replacements).to_numpy()):
        raise ValueError('The other305 columns changed')
    reconstruction=float(np.max(np.abs(old_advanced.to_numpy()-base[old_advanced.columns].to_numpy())))
    out.mkdir(parents=True,exist_ok=True)
    source_files=[PROTOCOL,Path(__file__),ROOT/'scripts/round_order_features_round13.py',
        ROOT/'scripts/advanced_features.py',ROOT/'scripts/round2_learning.py',
        ROOT/'scripts/residual_state_round12.py',ROOT/'scripts/train_residual_state_round12.py',
        ROOT/'scripts/train_models.py',ROOT/'scripts/train_round5.py',ROOT/'scripts/metrics.py',
        ROOT/'scripts/multilevel_features.py',ROOT/'scripts/train_distillation_round7.py']
    registry=dict(round=13,branch='historical_knockout_order',created_at_utc=datetime.now(timezone.utc).isoformat(),
        candidates=list(CANDIDATES),modes=list(MODES),base_spec=spec,feature_names=list(base),
        replacements=replacements,folds=list(FOLDS),global_fits=8,decision_threshold=.5,
        historical_lag_days=21,source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in source_files},
        protocol_sha256=sha256(PROTOCOL),inventory_sha256=sha256(inventory_file),target_sha256=target_sha,
        previous_artifact_sha256=source_hashes,final_test_evaluated=False,exploratory_after_2023=True,
        no_mixture_or_K_search=True)
    dump_json(out/'search_registry.json',registry)
    feature_metadata=dict(old_reconstruction_max_absolute_error=reconstruction,
        permitted_replacement_columns=replacements,actually_changed_columns=changed,
        unchanged_columns=305,unchanged_columns_exact=True,
        target_rows=len(rows),source_rows=len(inventory),
        old_advanced_metadata=old_advanced.attrs,new_advanced_metadata=new_advanced.attrs,
        replacement_metadata=reordered.attrs)
    dump_json(out/'feature_metadata.json',feature_metadata)
    np.savez_compressed(out/'feature_replacements.npz',match_id=rows.match_id.to_numpy(dtype=str),
        columns=np.asarray(replacements,dtype=str),values=reordered[replacements].to_numpy())
    predictions=[];checks={};populations=[];frozen=None;frozen_sha=None
    for year in (*FOLDS,2023):
        if year==2023:
            oof=pd.concat(predictions,ignore_index=True)
            oof.to_csv(out/'oof_predictions.csv',index=False)
            psel={n:oof[n].to_numpy() for n in CANDIDATES}
            gate=choose_procedure(oof.a_won.to_numpy(),psel,oof.season.to_numpy())
            pooled=select_single(oof.a_won.to_numpy(),psel,np.ones(len(oof),dtype=bool))
            frozen=dict(round=13,procedure_gate=gate,pooled_selection=pooled,
                recommendation=pooled['choice'] if gate['procedure']=='adopt_accuracy_model' else REFERENCE,
                frozen_at_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=registry['protocol_sha256'],
                historical_lag_days=21,decision_threshold=.5,final_test_evaluated=False,exploratory_after_2023=True)
            dump_json(out/'frozen_selection.json',frozen);frozen_sha=sha256(out/'frozen_selection.json')
            dump_json(out/'pre2023_freeze.json',dict(frozen_selection_sha256=frozen_sha,
                oof_predictions_sha256=sha256(out/'oof_predictions.csv'),recorded_at_utc=datetime.now(timezone.utc).isoformat()))
            print('FROZEN',json.dumps(frozen),flush=True)
        train,valid=temporal_masks(rows,year);vr=rows[valid]
        previous=old_valid if year==2023 else old_oof.loc[old_oof.season.eq(year)]
        models={}
        for mode in MODES:
            x=matrices[mode]
            model=fit_shared_control(spec,x[train],rows[train])
            models[mode]=model
            if mode==MODES[0]:
                checks[str(year)]=check_control(vr.a_won,model.predict_proba(x[valid]),previous[BASE].to_numpy())
            populations.append(dict(year=year,model=mode,training_rows=int(train.sum()),target_rows=int(valid.sum()),
                latest_training_date=str(pd.to_datetime(rows.tourney_date[train]).max()),
                earliest_query_cutoff=str(pd.to_datetime(vr.tourney_date).min()-pd.Timedelta(days=21)),
                design_width=int(model.design_width_),optimizer_iterations=int(model.estimator_.n_iter_[0])))
        if year==2023 and sha256(out/'frozen_selection.json')!=frozen_sha:
            raise ValueError('Pre-2023 frozen decision changed')
        bundle=dict(year=year,models=models,feature_names=list(base),base_spec=spec,frozen=frozen,
            frozen_selection_sha256=frozen_sha,registry=registry,training_match_ids=rows.match_id[train].tolist())
        p=predict_round_order(bundle,base[valid],reordered[valid])
        for mode in MODES:
            print(f'{year} {mode}: {correct(vr.a_won,p[mode])}/{len(vr)}, loss={mean_loss(vr.a_won.to_numpy(),p[mode].to_numpy()):.6f}',flush=True)
        joblib.dump(bundle,out/f'model_{year}.joblib')
        replay=predict_round_order(joblib.load(out/f'model_{year}.joblib'),base[valid],reordered[valid])
        if not np.array_equal(p.to_numpy(),replay.to_numpy()):
            raise ValueError('Saved models failed exact probability reproduction')
        p[REFERENCE]=previous[REFERENCE].to_numpy()
        frame=pd.concat([vr.reset_index(drop=True),p.reset_index(drop=True)],axis=1)
        if year<2023:
            predictions.append(frame)
        else:
            joblib.dump(bundle,out/'frozen_models.joblib')
            frame['rank_reference']=old_valid.rank_reference.to_numpy()
            frame['previous_round5_exploration']=old_valid.accuracy_grid_blend.to_numpy()
            frame.to_csv(out/'validation_predictions.csv',index=False)
    dump_json(out/'control_reproduction.json',checks)
    pd.DataFrame(populations).to_csv(out/'fit_populations.csv',index=False)
    all_names=[*CANDIDATES,*['raw_k32_'+m for m in MODES],'rank_reference','previous_round5_exploration']
    table=[]
    for name in all_names:
        scores=score_probabilities(zip(frame.match_id,frame.a_won),zip(frame.match_id,frame[name]))
        table.append(dict(model=name,recommended=name==frozen['recommendation'],**scores,
                          brier=float(np.mean((frame.a_won-frame[name])**2))))
    table=pd.DataFrame(table).sort_values(['accuracy','mean_log_loss'],ascending=[False,True])
    table.to_csv(out/'validation_comparison.csv',index=False)
    cv=[]
    for year in FOLDS:
        part=oof.loc[oof.season.eq(year)]
        for name in all_names[:5]:
            cv.append(dict(year=year,model=name,rows=len(part),correct=correct(part.a_won,part[name]),
                accuracy=correct(part.a_won,part[name])/len(part),mean_log_loss=mean_loss(part.a_won.to_numpy(),part[name].to_numpy())))
    pd.DataFrame(cv).to_csv(out/'temporal_cv.csv',index=False)
    pairs=[(MODES[1],MODES[0]),('raw_k32_'+MODES[1],'raw_k32_'+MODES[0])]
    matched=[];intervals={}
    for new,old in pairs:
        for year,part in [(y,oof.loc[oof.season.eq(y)]) for y in FOLDS]+[(2023,frame)]:
            matched.append(dict(year=year,candidate=new,control=old,rows=len(part),
                candidate_correct=correct(part.a_won,part[new]),control_correct=correct(part.a_won,part[old]),
                net_correct=correct(part.a_won,part[new])-correct(part.a_won,part[old]),
                loss_change=mean_loss(part.a_won.to_numpy(),part[new].to_numpy())-mean_loss(part.a_won.to_numpy(),part[old].to_numpy()),
                classifications_changed=int(np.count_nonzero((part[new].to_numpy()>=.5)!=(part[old].to_numpy()>=.5)))))
        intervals[new+'_vs_'+old]=dict(accuracy=accuracy_interval(frame,frame[old].to_numpy(),frame[new].to_numpy()),
            log_loss=cluster_interval(frame,frame[old].to_numpy(),frame[new].to_numpy()))
    pd.DataFrame(matched).to_csv(out/'matched_controls.csv',index=False)
    summary=dict(round=13,rows=2588,oof_rows=6130,target_correct=1812,recommendation=frozen['recommendation'],
        frozen_selection_sha256=frozen_sha,matched_intervals=intervals,global_fits=8,
        control_reproduction=checks,final_test_evaluated=False,exploratory_after_2023=True)
    dump_json(out/'summary.json',summary)
    for path,expected in registry['source_sha256'].items():
        if sha256(ROOT/path)!=expected:
            raise ValueError('Code/protocol changed during frozen experiment: '+path)
    dump_json(out/'run_manifest.json',dict(completed_at_utc=datetime.now(timezone.utc).isoformat(),
        artifact_sha256={p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file()}))
    print(table.to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
