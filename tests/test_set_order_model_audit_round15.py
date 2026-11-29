"""Synthetic, pre-fit controls for the independent model audit."""
from copy import deepcopy
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from scripts.audit_set_order_models_round15 import (
    MODES, CANDIDATES, REFERENCE, NEW_FIELDS, CONTROL_COLUMNS, REAL_COLUMNS, PSEUDO_COLUMNS,
    expected_specs, verify_matrices, independent_selection,
    manual_probabilities, training_gradient, verify_source_bindings, verify_prediction_schema,
    REQUIRED_SOURCE_BINDINGS, sha256,
)
from scripts.audit_residual_state_round12 import (
    audit_transform, independent_design, independent_fingerprint,
    _transform_hash,
)


def selection_fixture(gain=12):
    seasons = np.repeat([2020, 2021, 2022], [1214, 2388, 2528])
    rows = pd.DataFrame({'match_id': [f'q{i}' for i in range(len(seasons))],
                         'season': seasons, 'a_won': np.ones(len(seasons), dtype=int)})
    probabilities = pd.DataFrame({name: np.full(len(rows), .4) for name in CANDIDATES})
    early, late = seasons < 2022, seasons == 2022
    probabilities.loc[early, 'real_order'] = .6
    probabilities.loc[late, :] = .6
    late_ids = np.flatnonzero(late)
    probabilities.loc[late_ids[:20], :] = .4
    probabilities.loc[late_ids[:gain], 'real_order'] = .6
    return rows, probabilities


@pytest.mark.parametrize('gain,passed', [(12, False), (13, True)])
def test_exact_integer_gate(gain, passed):
    rows, p = selection_fixture(gain)
    result = independent_selection(rows, p)
    assert result['early_selected'] == 'real_order'
    assert result['net_correct'] == gain
    assert result['gate_passed'] is passed
    assert result['recommended'] == ('real_order' if passed else REFERENCE)


def test_2022_cannot_replace_the_early_gate_candidate():
    rows, p = selection_fixture(12)
    early = rows.season.lt(2022)
    p.loc[early, 'unordered'] = .6
    p.loc[0, 'unordered'] = .4
    p.loc[rows.season.eq(2022), 'unordered'] = .6
    result = independent_selection(rows, p)
    assert result['early_selected'] == 'real_order'
    assert result['pooled_selected'] == 'unordered'
    assert result['recommended'] == REFERENCE


def test_accuracy_gate_also_requires_loss_guard():
    rows, p = selection_fixture(13)
    late = np.flatnonzero(rows.season.eq(2022))
    p.loc[late[20:], 'real_order'] = .500001
    result = independent_selection(rows, p)
    assert result['net_correct'] == 13
    assert result['gate_loss_change'] > .005
    assert not result['gate_passed']


def test_guard_uses_right_side_addition_at_floating_boundary():
    from math import exp
    from scripts.audit_residual_state_round12 import independent_metrics
    rows, p = selection_fixture(13)
    late = rows.season.eq(2022)
    reference = np.full(2528, .52)
    reference[:13] = .4
    reference_loss = independent_metrics(np.ones(2528), reference)['mean_log_loss']
    limit = reference_loss+.005
    p.loc[late, REFERENCE] = reference
    p.loc[late, 'real_order'] = exp(-limit)
    result = independent_selection(rows, p)
    candidate_loss = result['gate_metrics']['real_order']['mean_log_loss']
    assert candidate_loss == limit
    # Subtraction rounds just beyond .005 although the registered comparison
    # is exactly on its inclusive boundary. The integer gain is exactly 13.
    assert candidate_loss-reference_loss > .005
    assert result['net_correct'] == 13 and result['gate_passed']
    p.loc[late, 'real_order'] *= 1-1e-12
    assert not independent_selection(rows, p)['gate_passed']


def test_reference_wins_when_new_candidates_are_worse():
    rows, p = selection_fixture()
    p.loc[:, REFERENCE] = .7
    result = independent_selection(rows, p)
    assert result['early_selected'] == REFERENCE
    assert result['pooled_selected'] == REFERENCE
    assert result['net_correct'] == 0 and result['recommended'] == REFERENCE


@pytest.mark.parametrize('corruption', ['wrong_year', 'extra_candidate', 'pseudo_candidate', 'misalignment', 'nonfinite', 'duplicate_id', 'missing_fold_row'])
def test_selection_rejects_invalid_or_nonforward_inputs(corruption):
    rows, p = selection_fixture()
    if corruption == 'wrong_year':
        rows.loc[0, 'season'] = 2023
    elif corruption == 'extra_candidate':
        p['posthoc'] = .7
    elif corruption == 'pseudo_candidate':
        p['pseudo_order'] = .999
    elif corruption == 'missing_fold_row':
        rows, p = rows.iloc[1:], p.iloc[1:]
    elif corruption == 'misalignment':
        p.index = p.index[::-1]
    elif corruption == 'nonfinite':
        p.loc[0, 'original'] = np.nan
    else:
        rows.loc[1, 'match_id'] = rows.loc[0, 'match_id']
    with pytest.raises(ValueError):
        independent_selection(rows, p)


def test_original_input_preservation_is_bitwise_not_approximate():
    old = pd.DataFrame(np.ones((4, 326)), columns=[f'old_{i}' for i in range(326)])
    extra = pd.DataFrame(np.zeros((4, 22)), columns=NEW_FIELDS)
    full = pd.concat([old, extra], axis=1)
    verify_matrices(old, extra, full)
    full.iloc[0, 0] = np.nextafter(1., 2.)
    with pytest.raises(AssertionError):
        verify_matrices(old, extra, full)


def base_spec():
    return {'name': 'synthetic', 'kind': 'odd_spline', 'family': 'odd_spline',
        'columns': ['elo_k32_diff', 'log_rank_diff', 'context'],
        'odd_columns': ['elo_k32_diff', 'log_rank_diff'],
        'spline_columns': ['elo_k32_diff'],
        'interactions': [['elo_k32_diff', 'context']],
        'params': {'C': .01, 'half_life': 3., 'shape_weight': .3, 'interaction_weight': .3}}


def test_nested_specs_preserve_every_old_basis_term():
    base = base_spec(); original = deepcopy(base)
    specs = expected_specs(base)
    assert base == original
    assert specs['original'] == {**original, 'name': 'original'}
    for name in ('unordered', 'real_order', 'pseudo_order'):
        spec = specs[name]
        assert spec['spline_columns'] == original['spline_columns']
        assert spec['params'] == original['params']
        assert spec['odd_columns'][:2] == original['odd_columns']
        assert spec['interactions'] == original['interactions']
    assert specs['unordered']['columns'] == specs['original']['columns']+list(CONTROL_COLUMNS)
    assert specs['real_order']['columns'] == specs['unordered']['columns']+list(REAL_COLUMNS)
    assert specs['pseudo_order']['columns'] == specs['unordered']['columns']+list(PSEUDO_COLUMNS)
    assert not set(PSEUDO_COLUMNS) & set(specs['real_order']['columns'])
    assert not set(REAL_COLUMNS) & set(specs['pseudo_order']['columns'])


def test_manual_design_train_scales_reload_and_symmetry_on_generated_data():
    from scripts.residual_state_round12 import fit_shared_control
    rng = np.random.default_rng(714)
    n = 180
    x = pd.DataFrame(rng.normal(size=(n, 3)), columns=['elo_k32_diff', 'log_rank_diff', 'context'])
    for name in NEW_FIELDS:
        x[name] = rng.normal(size=n)
    rows = pd.DataFrame({'match_id': [f'synthetic:{i}' for i in range(n)],
        'season': np.repeat([2018, 2019], n//2),
        'tourney_date': np.repeat(['2018-04-01', '2019-04-01'], n//2),
        'player_a_id': ['A']*n, 'player_b_id': ['B']*n,
        'a_won': rng.binomial(1, expit(x.elo_k32_diff))})
    for name, spec in expected_specs(base_spec()).items():
        model = fit_shared_control(spec, x, rows)
        assert audit_transform(model, x) <= 1e-12
        assert model.residual_training_fingerprint_ == independent_fingerprint(x, rows, spec['columns'])
        assert model.residual_transform_sha256_ == _transform_hash(model)
        expected = manual_probabilities(model, x)
        np.testing.assert_allclose(expected, model.predict_proba(x), atol=1e-14, rtol=0)
        mirror = x.copy(); mirror.loc[:, spec['odd_columns']] *= -1
        np.testing.assert_allclose(expected+manual_probabilities(model, mirror), 1., atol=3e-16, rtol=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.joblib';joblib.dump(model, path)
            np.testing.assert_array_equal(expected, manual_probabilities(joblib.load(path), x))
        # Check one independent gradient coordinate using objective differences.
        design = independent_design(model, x); beta = model.estimator_.coef_[0].copy()
        weights = 2. ** (-(2019-rows.season.to_numpy())/3.)
        analytic = design.T @ (weights*(expit(design@beta)-rows.a_won.to_numpy()))+beta/.01
        def objective(b):
            z = design@b
            return float(weights@(np.logaddexp(0., z)-rows.a_won.to_numpy()*z)+.5*(b@b)/.01)
        step = np.zeros_like(beta); step[0] = 1e-5
        numerical = (objective(beta+step)-objective(beta-step))/(2e-5)
        assert abs(numerical-analytic[0]) < 1e-7
        assert training_gradient(model, x, rows)['max_weight_scaled_gradient'] < .001


def source_fixture(root):
    source = root/'results/round15'; source.mkdir(parents=True)
    for name in REQUIRED_SOURCE_BINDINGS:
        path = root/name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('synthetic dependency')
    (source/'feature_artifact_audit.json').write_text(json.dumps({
        'status': 'passed', 'target_rows': 36421, 'final_test_evaluated': False,
        'final_2024_2025_raw_opened': False}))
    (source/'source_records.csv.gz').write_bytes(b'synthetic qualified input')
    ready = dict(empirical_fit_started=False, source_admission=True, final_test_evaluated=False,
        readiness={role: {'ready': True} for role in ('features', 'research', 'audit')},
        source_sha256={name: sha256(root/name) for name in REQUIRED_SOURCE_BINDINGS},
        input_sha256={'results/round15/source_records.csv.gz': sha256(source/'source_records.csv.gz')})
    registry = dict(source_sha256=deepcopy(ready['source_sha256']), input_sha256=deepcopy(ready['input_sha256']))
    write_source_fixture(source, ready, registry)
    return source, ready, registry


def write_source_fixture(source, ready, registry):
    (source/'pre_fit_readiness.json').write_text(json.dumps(ready))
    for key, name in {'source_readiness_sha256': 'pre_fit_readiness.json',
        'source_manifest_sha256': 'source_manifest.json',
        'source_qualification_sha256': 'source_qualification.json',
        'source_feature_audit_sha256': 'feature_artifact_audit.json'}.items():
        registry[key] = sha256(source/name)


@pytest.mark.parametrize('corruption', [
    'input_changed', 'input_missing', 'input_binding_disagreement', 'source_missing',
    'source_changed', 'source_binding_disagreement', 'readiness_file_changed',
    'role_missing', 'role_string', 'source_unready', 'fit_started', 'final_opened',
    'audit_failed', 'audit_wrong_rows', 'audit_final_opened'])
def test_independent_source_readiness_and_input_hash_contract(tmp_path, corruption):
    source, ready, registry = source_fixture(tmp_path)
    verify_source_bindings(registry, source, tmp_path)
    if corruption == 'input_changed':
        (source/'source_records.csv.gz').write_bytes(b'changed')
    elif corruption == 'input_missing':
        registry['input_sha256'] = ready['input_sha256'] = {}
    elif corruption == 'input_binding_disagreement':
        registry['input_sha256']['results/round15/source_records.csv.gz'] = 'bad'
    elif corruption == 'source_missing':
        registry['source_sha256'] = ready['source_sha256'] = {}
    elif corruption == 'source_changed':
        (tmp_path/'scripts/train_set_order_round15.py').write_text('changed')
    elif corruption == 'source_binding_disagreement':
        registry['source_sha256']['scripts/train_set_order_round15.py'] = 'bad'
    elif corruption == 'role_missing':
        del ready['readiness']['audit']
    elif corruption == 'role_string':
        ready['readiness']['research']['ready'] = 'true'
    elif corruption == 'source_unready':
        ready['source_admission'] = False
    elif corruption == 'fit_started':
        ready['empirical_fit_started'] = True
    elif corruption == 'final_opened':
        ready['final_test_evaluated'] = True
    elif corruption.startswith('audit_'):
        path = source/'feature_artifact_audit.json'; value = json.loads(path.read_text())
        key, bad = {'audit_failed': ('status', 'failed'), 'audit_wrong_rows': ('target_rows', 36420),
                    'audit_final_opened': ('final_2024_2025_raw_opened', True)}[corruption]
        value[key] = bad; path.write_text(json.dumps(value))
        ready['source_sha256'][str(path.relative_to(tmp_path))] = sha256(path)
        registry['source_sha256'] = deepcopy(ready['source_sha256'])
    write_source_fixture(source, ready, registry)
    if corruption == 'readiness_file_changed':
        (source/'pre_fit_readiness.json').write_text('{}')
    with pytest.raises(AssertionError):
        verify_source_bindings(registry, source, tmp_path)


def prediction_fixture():
    years = np.repeat([2020, 2021, 2022, 2023], [1214, 2388, 2528, 2588])
    rows = pd.DataFrame({'match_id': [f'synthetic:{i}' for i in range(len(years))],
                         'season': years, 'a_won': np.ones(len(years), int)})
    oof = rows[rows.season.lt(2023)].reset_index(drop=True)
    valid = rows[rows.season.eq(2023)].reset_index(drop=True)
    for frame in (oof, valid):
        for name in (*MODES, REFERENCE):
            frame[name] = .6
    valid['rank_reference'] = .55
    valid['previous_round5_exploration'] = .57
    return rows, oof, valid


@pytest.mark.parametrize('corruption', [
    'extra_oof', 'missing_pseudo', 'extra_valid', 'missing_reference', 'column_order',
    'duplicate_column', 'duplicate_id', 'missing_row', 'reordered_rows', 'altered_label'])
def test_exact_five_oof_seven_validation_columns_and_full_identity(corruption):
    rows, oof, valid = prediction_fixture()
    verify_prediction_schema(rows, oof, valid)
    if corruption == 'extra_oof': oof['unregistered'] = .8
    elif corruption == 'missing_pseudo': oof = oof.drop(columns='pseudo_order')
    elif corruption == 'extra_valid': valid['unregistered'] = .8
    elif corruption == 'missing_reference': valid = valid.drop(columns=REFERENCE)
    elif corruption == 'column_order': oof = oof.loc[:, oof.columns[::-1]]
    elif corruption == 'duplicate_column': valid = pd.concat([valid, valid[['original']]], axis=1)
    elif corruption == 'duplicate_id': valid.loc[1, 'match_id'] = valid.loc[0, 'match_id']
    elif corruption == 'missing_row': oof = oof.iloc[1:]
    elif corruption == 'reordered_rows': valid = valid.iloc[::-1]
    elif corruption == 'altered_label': valid.loc[0, 'a_won'] = 0
    with pytest.raises(AssertionError):
        verify_prediction_schema(rows, oof, valid)


def test_full_design_widths_and_only_five_declared_contrasts():
    from scripts.audit_set_order_models_round15 import PAIRS
    odd = [f'old_{i}_diff' for i in range(188)]
    even = [f'context_{i}' for i in range(11)]
    spec = {**base_spec(), 'columns': odd+even, 'odd_columns': odd,
            'spline_columns': odd[:9], 'interactions': [[odd[i], even[i % 11]] for i in range(14)]}
    assert [len(s['odd_columns']) + 6*len(s['spline_columns']) + len(s['interactions'])
            for s in expected_specs(spec).values()] == [256, 274, 276, 276]
    assert PAIRS == (('unordered', 'original'), ('real_order', 'unordered'),
                     ('pseudo_order', 'unordered'), ('real_order', 'pseudo_order'), ('real_order', 'original'))
