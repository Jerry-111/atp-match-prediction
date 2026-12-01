"""Verify the published selection and artifact integrity without raw data."""
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scripts.metrics import score_probabilities

PACKAGE=Path(__file__).resolve().parents[1]/'models/adopted_opening_history'


def test_pinned_artifacts_and_original_selection():
    manifest=json.loads((PACKAGE/'manifest.json').read_text())
    assert manifest['model_name']=='history_linear_C0.03_alpha1'
    assert manifest['alpha']==1 and manifest['C']==.03 and manifest['threshold']==.5
    for name,expected in manifest['artifacts'].items():
        assert hashlib.sha256((PACKAGE/name).read_bytes()).hexdigest()==expected
    assert manifest['replay']['new_fits']==0


def test_all_saved_predictions_reproduce_reported_score():
    frame=pd.read_csv(PACKAGE/'validation_predictions.csv')
    assert frame.match_id.is_unique and frame.season.eq(2023).all()
    score=score_probabilities(zip(frame.match_id,frame.a_won),zip(frame.match_id,frame.adopted_probability))
    assert score['matches']==2588 and score['correct']==1760
    manifest=json.loads((PACKAGE/'manifest.json').read_text())
    assert abs(score['mean_log_loss']-manifest['development_2023']['mean_log_loss'])<1e-14


def test_loaded_model_keeps_direction_and_exact_fallback():
    manifest=json.loads((PACKAGE/'manifest.json').read_text())
    model=joblib.load(PACKAGE/'model.joblib')
    assert len(model.spec['columns'])==manifest['feature_count']==190
    assert np.isfinite(model.beta_).all() and (model.scale_>0).all()
    x=pd.DataFrame(0.,index=range(4),columns=manifest['input_columns'])
    x['quote_available']=[1,1,0,0]
    x['quote_logit_diff']=[.7,-.7,.3,-.3]
    x['reference_probability']=[.6,.4,.123456789,.876543211]
    p=model.predict_proba(x,alpha=manifest['alpha'])
    assert abs(p[0]+p[1]-1)<1e-14
    np.testing.assert_array_equal(p[2:],x.reference_probability.to_numpy()[2:])
