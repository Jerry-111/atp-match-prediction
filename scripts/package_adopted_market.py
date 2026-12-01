"""Package and replay the user-adopted R8 opening/history model; never fit."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import platform
import joblib
import numpy as np
import pandas as pd
from scripts.metrics import score_probabilities

ROOT=Path(__file__).resolve().parents[1]
NAME='history_linear_C0.03_alpha1'


def package(source_root=ROOT):
    source_root=Path(source_root)
    out=ROOT/'models/adopted_opening_history'
    out.mkdir(parents=True,exist_ok=True)
    existing=out/'manifest.json'
    if existing.exists():
        for relative,expected in json.loads(existing.read_text())['source_sha256'].items():
            if hashlib.sha256((source_root/relative).read_bytes()).hexdigest()!=expected:
                raise ValueError(f'Pinned adopted-model source changed: {relative}')
    folder=source_root/'results/round8/market_residual/opening'
    source=folder/'frozen_models.joblib'
    # Only deserialize the existing project archive, never an untrusted upload.
    model=joblib.load(source)['models']['history_linear_C0.03']
    assert model.spec['kind']=='linear' and model.spec['C']==.03
    joblib.dump(model,out/'model.joblib',compress=3)
    columns=list(dict.fromkeys(model.spec['columns']+['quote_logit_diff','quote_available','reference_probability']))
    target_file=source_root/'results/round3/development_targets.csv'
    feature_file=folder/'development_features.csv'
    target=pd.read_csv(target_file,usecols=['match_id','season'])
    assert target.season.le(2023).all()
    target=target[target.season.isin((2021,2022,2023))].reset_index(drop=True)
    x=pd.read_csv(feature_file,usecols=columns)
    assert len(x)==len(target) and target.season.le(2023).all()
    x=x.loc[target.season.eq(2023)].copy()
    ids=target.loc[target.season.eq(2023),'match_id'].to_numpy()
    prediction_file=folder/'validation_predictions.csv'
    frame=pd.read_csv(prediction_file,usecols=['match_id','season','tourney_date','a_won','raw_market',NAME])
    assert np.array_equal(ids,frame.match_id) and frame.season.eq(2023).all()
    p=joblib.load(out/'model.joblib').predict_proba(x,alpha=1.)
    np.testing.assert_allclose(p,frame[NAME],atol=1e-12,rtol=0)
    score=score_probabilities(zip(ids,frame.a_won),zip(ids,p))
    assert score['correct']==1760 and score['matches']==2588
    missing=x.quote_available.eq(0).to_numpy()
    assert np.array_equal(p[missing],x.reference_probability.to_numpy()[missing])
    frame=frame.rename(columns={'raw_market':'pinnacle_opening',NAME:'adopted_probability'})
    frame.to_csv(out/'validation_predictions.csv',index=False)
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    manifest=dict(schema_version=1,adopted_date='2026-11-30',
        decision='User adopts original 68.01% opening plus history candidate for project use',
        model_name=NAME,condition='Pinnacle opening via Valuebetennis; quote-level timestamps absent',
        C=.03,alpha=1.,threshold=.5,tie_rule='Predict player A when p(A) >= .5',
        fit_seasons=[2021,2022],fit_rows=int(model.training_rows_),input_columns=columns,
        feature_count=len(model.spec['columns']),historical_cutoff='T-21 per existing feature pipeline',
        fallback='Exact supplied R4 reference_probability when quote_available=0',
        development_2023=score,
        selection_status='Post-hoc user choice after reused 2023 development comparisons; not independent test evidence',
        final_holdout='2024–2025 closed',
        source_sha256={str(f.relative_to(source_root)):sha(f) for f in [source,target_file,feature_file,prediction_file]},
        artifacts={f.name:sha(f) for f in [out/'model.joblib',out/'validation_predictions.csv']},
        replay=dict(max_absolute_error=float(np.max(np.abs(p-frame.adopted_probability.to_numpy()))),
                    missing_quote_rows=int(missing.sum()),exact_missing_fallback=True,new_fits=0),
        environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,joblib=joblib.__version__))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(score=score,replay=manifest['replay'],model_bytes=(out/'model.joblib').stat().st_size),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,default=ROOT)
    package(parser.parse_args().source_root)
