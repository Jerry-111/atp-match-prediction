"""Synthetic, pre-fit controls for the independent model audit."""
from copy import deepcopy
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from scripts.audit_mcp_round14 import (
    MODES, REFERENCE, NEW_FIELDS, EXPOSURE_ODD, EXPOSURE_EVEN, DIRECTION_ODD,
    expected_specs, verify_matrices, independent_selection,
    manual_probabilities, training_gradient,
)
from scripts.audit_residual_state_round12 import (
    audit_transform, independent_design, independent_fingerprint,
    _transform_hash,
)


def selection_fixture(gain=12):
    seasons = np.repeat([2020, 2021, 2022], [1214, 2388, 2528])
    rows = pd.DataFrame({'match_id': [f'q{i}' for i in range(len(seasons))],
                         'season': seasons, 'a_won': np.ones(len(seasons), dtype=int)})
    probabilities = pd.DataFrame({name: np.full(len(rows), .4) for name in (*MODES, REFERENCE)})
    early, late = seasons < 2022, seasons == 2022
    probabilities.loc[early, 'chart_direction'] = .6
    probabilities.loc[late, :] = .6
    late_ids = np.flatnonzero(late)
    probabilities.loc[late_ids[:20], :] = .4
    probabilities.loc[late_ids[:gain], 'chart_direction'] = .6
    return rows, probabilities


@pytest.mark.parametrize('gain,passed', [(12, False), (13, True)])
def test_exact_integer_gate(gain, passed):
    rows, p = selection_fixture(gain)
    result = independent_selection(rows, p)
    assert result['early_selected'] == 'chart_direction'
    assert result['net_correct'] == gain
    assert result['gate_passed'] is passed
    assert result['recommended'] == ('chart_direction' if passed else REFERENCE)


def test_2022_cannot_replace_the_early_gate_candidate():
    rows, p = selection_fixture(12)
    early = rows.season.lt(2022)
    p.loc[early, 'chart_coverage'] = .6
    p.loc[0, 'chart_coverage'] = .4
    p.loc[rows.season.eq(2022), 'chart_coverage'] = .6
    result = independent_selection(rows, p)
    assert result['early_selected'] == 'chart_direction'
    assert result['pooled_selected'] == 'chart_coverage'
    assert result['recommended'] == REFERENCE


def test_accuracy_gate_also_requires_loss_guard():
    rows, p = selection_fixture(13)
    late = np.flatnonzero(rows.season.eq(2022))
    p.loc[late[20:], 'chart_direction'] = .500001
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
    p.loc[late, 'chart_direction'] = exp(-limit)
    result = independent_selection(rows, p)
    candidate_loss = result['gate_metrics']['chart_direction']['mean_log_loss']
    assert candidate_loss == limit
    # Subtraction rounds just beyond .005 although the registered comparison
    # is exactly on its inclusive boundary. The integer gain is exactly 13.
    assert candidate_loss-reference_loss > .005
    assert result['net_correct'] == 13 and result['gate_passed']
    p.loc[late, 'chart_direction'] *= 1-1e-12
    assert not independent_selection(rows, p)['gate_passed']


def test_reference_wins_when_new_candidates_are_worse():
    rows, p = selection_fixture()
    p.loc[:, REFERENCE] = .7
    result = independent_selection(rows, p)
    assert result['early_selected'] == REFERENCE
    assert result['pooled_selected'] == REFERENCE
    assert result['net_correct'] == 0 and result['recommended'] == REFERENCE


@pytest.mark.parametrize('corruption', ['wrong_year', 'extra_candidate', 'misalignment', 'nonfinite', 'duplicate_id'])
def test_selection_rejects_invalid_or_nonforward_inputs(corruption):
    rows, p = selection_fixture()
    if corruption == 'wrong_year':
        rows.loc[0, 'season'] = 2023
    elif corruption == 'extra_candidate':
        p['posthoc'] = .7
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
    extra = pd.DataFrame(np.zeros((4, 14)), columns=NEW_FIELDS)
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
    for name in ('chart_coverage', 'chart_direction'):
        spec = specs[name]
        assert spec['spline_columns'] == original['spline_columns']
        assert spec['params'] == original['params']
        assert spec['odd_columns'][:2] == original['odd_columns']
        assert spec['interactions'][0] == original['interactions'][0]
    assert specs['chart_direction']['columns'] == specs['chart_coverage']['columns']+list(DIRECTION_ODD)


def test_manual_design_train_scales_reload_and_symmetry_on_generated_data():
    from scripts.residual_state_round12 import fit_shared_control
    rng = np.random.default_rng(714)
    n = 180
    x = pd.DataFrame(rng.normal(size=(n, 3)), columns=['elo_k32_diff', 'log_rank_diff', 'context'])
    for name in NEW_FIELDS:
        x[name] = rng.uniform(.1, 2., n) if name in EXPOSURE_EVEN else rng.normal(size=n)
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
