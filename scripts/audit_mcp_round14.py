"""Independent Round 14 saved-model, selection and feature audit; no fitting.

The production predictor is used only to test its public reload interface.
Selection, spline design, train-only transforms, gradients and metrics are
calculated independently. The separate feature oracle rebuilds all new fields.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from scripts.audit_residual_state_round12 import (
    audit_transform, independent_design, independent_fingerprint,
    independent_interval, independent_metrics, independent_outer_indices,
    _transform_hash,
)

ROOT = Path(__file__).resolve().parents[1]
MODES = ('original', 'chart_coverage', 'chart_direction')
REFERENCE = 'previous_probability_recommendation'
BASE = 'all_inputs_spline_C0.01'
EXPOSURE_ODD = ('mcp_chart_count_log_diff', 'mcp_chart_weight_log_diff',
    'mcp_deuce_count_log_diff', 'mcp_ad_count_log_diff',
    'mcp_latest_chart_age_log_diff', 'mcp_deuce_missing_diff', 'mcp_ad_missing_diff')
EXPOSURE_EVEN = ('mcp_chart_weight_log_sum', 'mcp_both_available')
DIRECTION_ODD = ('mcp_deuce_wide_diff', 'mcp_deuce_t_diff',
                 'mcp_ad_wide_diff', 'mcp_ad_t_diff', 'mcp_direction_entropy_diff')
NEW_FIELDS = (*EXPOSURE_ODD, *EXPOSURE_EVEN, *DIRECTION_ODD)
INTERACTIONS = [['elo_k32_diff', 'mcp_chart_weight_log_sum'],
                ['log_rank_diff', 'mcp_chart_weight_log_sum'],
                ['elo_k32_diff', 'mcp_both_available']]
PAIRS = (('chart_coverage', 'original'), ('chart_direction', 'chart_coverage'),
         ('chart_direction', 'original'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b, tolerance=1e-10):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise AssertionError('Finite identically shaped arrays required')
    error = float(np.max(np.abs(a-b), initial=0.))
    if error > tolerance:
        raise AssertionError(f'{error} exceeds {tolerance}')
    return error


def expected_specs(base):
    """Construct the registered nested structures without production helpers."""
    result = {}
    for mode in MODES:
        spec = deepcopy(base)
        spec['name'] = mode
        if mode != 'original':
            spec['columns'].extend((*EXPOSURE_ODD, *EXPOSURE_EVEN))
            spec['odd_columns'].extend(EXPOSURE_ODD)
            spec['interactions'].extend(deepcopy(INTERACTIONS))
        if mode == 'chart_direction':
            spec['columns'].extend(DIRECTION_ODD)
            spec['odd_columns'].extend(DIRECTION_ODD)
        if len(set(spec['columns'])) != len(spec['columns']):
            raise ValueError('Old/new model input collision')
        result[mode] = spec
    return result


def verify_matrices(old, extra, full):
    if (old.shape[1] != 326 or list(extra) != list(NEW_FIELDS)
            or not old.index.equals(extra.index) or not old.index.equals(full.index)
            or list(full) != [*old, *NEW_FIELDS] or full.columns.duplicated().any()
            or old.index.duplicated().any()):
        raise ValueError('Exact aligned 326+14 input layout required')
    if not np.isfinite(full.to_numpy(dtype=float)).all():
        raise ValueError('Finite model inputs required')
    np.testing.assert_array_equal(old, full.loc[:, old.columns])
    np.testing.assert_array_equal(extra, full.loc[:, NEW_FIELDS])


def independent_selection(rows, predictions):
    names = (*MODES, REFERENCE)
    if (not rows.index.equals(predictions.index) or rows.index.duplicated().any()
            or rows.match_id.duplicated().any() or predictions.columns.duplicated().any()
            or set(predictions) != set(names)):
        raise ValueError('Exact aligned four-candidate inputs required')
    years = rows.season.to_numpy()
    if dict(pd.Series(years).value_counts()) != {2020: 1214, 2021: 2388, 2022: 2528}:
        raise ValueError('Only the full 6130 forward rows can select candidates')
    y = rows.a_won.to_numpy()
    # The selection loss has the registered 1e-8 clipping; classification is
    # unchanged by that clipping. Validate probabilities before clipping.
    for name in names:
        independent_metrics(y, predictions[name])
    def metrics(mask):
        return {name: independent_metrics(y[mask], np.clip(predictions[name].to_numpy()[mask], 1e-8, 1-1e-8))
                for name in names}
    def choose(mask):
        scores = metrics(mask)
        eligible = [n for n in names if scores[n]['mean_log_loss'] <= scores[REFERENCE]['mean_log_loss']+.005]
        winner = min(eligible, key=lambda n: (-scores[n]['correct'], scores[n]['mean_log_loss'], n))
        return winner, scores, sorted(eligible)
    early, early_scores, eligible = choose(np.isin(years, (2020, 2021)))
    pooled, pooled_scores, _ = choose(np.ones(len(rows), dtype=bool))
    gate = metrics(years == 2022)
    gain = gate[early]['correct']-gate[REFERENCE]['correct']
    loss_change = gate[early]['mean_log_loss']-gate[REFERENCE]['mean_log_loss']
    passed = bool(gain >= 13 and gate[early]['mean_log_loss'] <=
                  gate[REFERENCE]['mean_log_loss']+.005)
    return dict(early_selected=early, pooled_selected=pooled, gate_passed=passed,
        recommended=pooled if passed else REFERENCE, net_correct=gain,
        gate_loss_change=loss_change, early_eligible=eligible,
        early_metrics=early_scores, pooled_metrics=pooled_scores, gate_metrics=gate)


def manual_probabilities(model, x):
    return np.clip(expit(independent_design(model, x) @ model.estimator_.coef_[0]), 1e-8, 1-1e-8)


def training_gradient(model, x, rows):
    design = independent_design(model, x)
    beta = model.estimator_.coef_[0]
    weights = 2. ** (-(int(rows.season.max())-rows.season.to_numpy())/3.)
    residual = weights * (expit(design @ beta)-rows.a_won.to_numpy())
    gradient = design.T @ residual + beta/.01
    return dict(max_gradient=float(np.max(np.abs(gradient))),
        max_weight_scaled_gradient=float(np.max(np.abs(gradient))/weights.sum()),
        total_weight=float(weights.sum()), anchor_season=int(rows.season.max()))


def run_audit(out):
    from scripts.train_mcp_round14 import predict_mcp
    from scripts.audit_mcp_features_round14 import independent_features

    out = Path(out)
    registry = json.loads((out/'search_registry.json').read_text())
    manifest = json.loads((out/'run_manifest.json').read_text())
    for name, digest in manifest['artifact_sha256'].items():
        assert sha256(out/name) == digest, name
    for path, digest in registry['source_sha256'].items():
        assert sha256(ROOT/path) == digest, path
    for name, digest in registry['previous_artifact_sha256'].items():
        assert sha256(ROOT/'results/round5'/name) == digest, name
    source_dir = ROOT/'results/round14'
    bindings = {'source_readiness_sha256': 'pre_fit_readiness.json',
        'source_manifest_sha256': 'source_manifest.json',
        'source_qualification_sha256': 'source_qualification.json',
        'source_audit_sha256': 'source_artifact_audit.json', 'semantic_audit_sha256': 'semantic_audit.json'}
    for key, filename in bindings.items():
        assert registry[key] == sha256(source_dir/filename), key
    readiness = json.loads((source_dir/'pre_fit_readiness.json').read_text())
    assert readiness['empirical_fit_started'] is False and readiness['conditional_source_admission'] is True
    assert set(readiness['readiness']) == {'features', 'research', 'audit'}
    assert all(item['ready'] for item in readiness['readiness'].values())
    assert readiness['source_sha256'] == registry['source_sha256']
    target_path = ROOT/'results/round3/development_targets.csv'
    assert sha256(target_path) == registry['target_sha256']
    rows = pd.read_csv(target_path)
    base = pd.read_csv(ROOT/'results/round5/development_features.csv')
    assert len(rows) == 36421 and base.shape == (36421, 326)
    prior_registry = json.loads((ROOT/'results/round5/search_registry.json').read_text())
    prior_spec, = [s for s in prior_registry['candidates'] if s['name'] == BASE]
    specs = expected_specs(prior_spec)
    assert registry['specs'] == specs
    assert len(prior_spec['columns']) == 199 and len(prior_spec['odd_columns']) == 188
    assert len(prior_spec['spline_columns']) == 9 and len(prior_spec['interactions']) == 14
    assert registry['old_feature_names'] == list(base) and registry['new_feature_names'] == list(NEW_FIELDS)
    assert registry['global_fits'] == 12 and set(registry['candidates']) == {*MODES, REFERENCE}
    source_manifest = json.loads((source_dir/'source_manifest.json').read_text())
    charts = pd.read_csv(source_dir/'qualified_charts.csv.gz', dtype={'player_id': str, 'opponent_id': str})
    rebuilt = independent_features(rows.drop(columns='a_won'), charts, source_manifest['snapshots'])
    stored = np.load(out/'mcp_features.npz', allow_pickle=False)
    assert np.array_equal(stored['match_id'], rows.match_id.to_numpy(str))
    assert stored['columns'].tolist() == list(NEW_FIELDS)
    extra = pd.DataFrame(stored['values'], columns=stored['columns'], index=rows.index)
    assert rebuilt.index.equals(rows.index) and list(rebuilt) == list(NEW_FIELDS)
    feature_error = close(rebuilt, extra, 1e-12)
    full = pd.concat([base, extra], axis=1)
    verify_matrices(base, extra, full)
    # The producer writes round-trippable decimal floats. Do not introduce a
    # different CSV parsing approximation while checking exact saved values.
    oof, valid = [pd.read_csv(out/f'{name}_predictions.csv', float_precision='round_trip') for name in ('oof', 'validation')]
    old_oof, old_valid = [pd.read_csv(ROOT/f'results/round5/{name}_predictions.csv') for name in ('oof', 'validation')]
    for expected, observed in [(rows[rows.season.isin((2020, 2021, 2022))], oof), (rows[rows.season.eq(2023)], valid)]:
        assert expected[['match_id', 'season', 'a_won']].reset_index(drop=True).equals(observed[['match_id', 'season', 'a_won']])
    assert len(oof) == 6130 and len(valid) == 2588
    selected = independent_selection(oof, oof[[*MODES, REFERENCE]])
    frozen = json.loads((out/'frozen_selection.json').read_text())
    gate = frozen['procedure_gate']
    assert gate['early_selection']['choice'] == selected['early_selected']
    assert gate['early_selection']['eligible_models'] == selected['early_eligible']
    assert gate['net_correct'] == selected['net_correct'] and gate['required_net_correct'] == 13
    assert (gate['procedure'] == 'adopt_accuracy_model') == selected['gate_passed']
    assert frozen['pooled_selection']['choice'] == selected['pooled_selected']
    assert frozen['recommendation'] == selected['recommended']
    for name in ('reference', 'candidate'):
        metric = selected['gate_metrics'][REFERENCE if name == 'reference' else selected['early_selected']]
        assert gate[name+'_correct'] == metric['correct']
        close(gate[name+'_log_loss'], metric['mean_log_loss'], 1e-12)
    freeze = json.loads((out/'pre2023_freeze.json').read_text())
    assert freeze['frozen_selection_sha256'] == sha256(out/'frozen_selection.json')
    assert freeze['oof_sha256'] == sha256(out/'oof_predictions.csv')
    assert pd.Timestamp(freeze['recorded_at_utc']) < pd.Timestamp(manifest['completed_at_utc'])
    errors = dict(probability=0., reload=0., old_control=0., transform=0., symmetry=0., batching=0., permutation=0., interval=0.)
    checks, controlled_rows = [], 0
    recorded_controls = json.loads((out/'control_reproduction.json').read_text())
    populations = pd.read_csv(out/'fit_populations.csv')
    assert len(populations) == 12
    for year in (2020, 2021, 2022, 2023):
        bundle = joblib.load(out/f'model_{year}.joblib')
        assert bundle['registry'] == registry and bundle['year'] == year
        assert bundle['specs'] == specs and set(bundle['models']) == set(MODES)
        assert bundle['old_feature_names'] == list(base) and bundle['new_feature_names'] == list(NEW_FIELDS)
        fit, cutoff = independent_outer_indices(rows, year)
        query = rows.season.eq(year)
        assert bundle['training_match_ids'] == rows.loc[fit, 'match_id'].tolist()
        saved = valid if year == 2023 else oof[oof.season.eq(year)]
        previous = old_valid if year == 2023 else old_oof[old_oof.season.eq(year)]
        assert saved.match_id.tolist() == previous.match_id.tolist()
        reloaded = predict_mcp(bundle, base.loc[query], extra.loc[query])
        errors['reload'] = max(errors['reload'], close(reloaded, saved[list(MODES)], 0.))
        close(saved[REFERENCE], previous[REFERENCE], 0.)
        control_error = close(reloaded.original, previous[BASE], 1e-10)
        errors['old_control'] = max(errors['old_control'], control_error)
        np.testing.assert_array_equal(reloaded.original.to_numpy() >= .5, previous[BASE].to_numpy() >= .5)
        control_record = recorded_controls[str(year)]
        assert control_record['rows'] == len(saved) and control_record['classification_changes'] == 0
        close(control_record['max_absolute_error'], control_error, 0.)
        assert control_record['correct'] == independent_metrics(saved.a_won, reloaded.original)['correct']
        if year == 2023:
            final = joblib.load(out/'frozen_models.joblib')
            assert final['frozen'] == frozen and final['frozen_selection_sha256'] == freeze['frozen_selection_sha256']
            close(reloaded, predict_mcp(final, base.loc[query], extra.loc[query]), 0.)
        for mode, width in zip(MODES, (256, 266, 271)):
            model = bundle['models'][mode]
            assert model.spec == specs[mode] and model.design_width_ == width
            assert model.residual_training_match_ids_ == tuple(rows.loc[fit, 'match_id'])
            assert model.residual_training_fingerprint_ == independent_fingerprint(full.loc[fit], rows.loc[fit], specs[mode]['columns'])
            assert model.residual_transform_sha256_ == _transform_hash(model)
            errors['transform'] = max(errors['transform'], audit_transform(model, full.loc[fit]))
            p = manual_probabilities(model, full.loc[query])
            errors['probability'] = max(errors['probability'], close(p, saved[mode]))
            np.testing.assert_array_equal(p >= .5, saved[mode].to_numpy() >= .5)
            if mode == 'original':
                controlled_rows += len(p)
                close(p, previous[BASE], 1e-10)
                np.testing.assert_array_equal(p >= .5, previous[BASE].to_numpy() >= .5)
            parameters = model.estimator_.get_params()
            assert parameters['C'] == .01 and parameters['fit_intercept'] is False
            assert parameters['max_iter'] == 2000 and int(model.estimator_.n_iter_[0]) < 2000
            gradient = training_gradient(model, full.loc[fit], rows.loc[fit])
            assert np.isfinite(gradient['max_weight_scaled_gradient'])
            checks.append(dict(year=year, mode=mode, training_rows=len(fit), cutoff=cutoff, **gradient))
            pop, = populations.loc[populations.year.eq(year) & populations.model.eq(mode)].to_dict('records')
            assert pop['training_rows'] == len(fit) and pop['target_rows'] == int(query.sum()) and pop['design_width'] == width
            assert pd.Timestamp(pop['latest_training_date']) == pd.to_datetime(rows.loc[fit, 'tourney_date']).max()
            assert pd.Timestamp(pop['earliest_query_cutoff']) == pd.Timestamp(cutoff)
            assert pop['optimizer_iterations'] == int(model.estimator_.n_iter_[0])
        old_swap, new_swap = base.loc[query].copy(), extra.loc[query].copy()
        old_swap.loc[:, [c for c in old_swap if c.endswith('_diff')]] *= -1
        new_swap.loc[:, [*EXPOSURE_ODD, *DIRECTION_ODD]] *= -1
        swapped = predict_mcp(bundle, old_swap, new_swap)
        errors['symmetry'] = max(errors['symmetry'], close(reloaded+swapped, np.ones(reloaded.shape)))
        ix = np.flatnonzero(query)
        chunks = pd.concat([predict_mcp(bundle, base.iloc[j], extra.iloc[j]) for j in np.array_split(ix, 4)])
        reverse = predict_mcp(bundle, base.loc[query].iloc[::-1], extra.loc[query].iloc[::-1]).iloc[::-1]
        errors['batching'] = max(errors['batching'], close(chunks, reloaded))
        errors['permutation'] = max(errors['permutation'], close(reverse, reloaded))
        np.testing.assert_array_equal(chunks.to_numpy() >= .5, reloaded.to_numpy() >= .5)
        np.testing.assert_array_equal(reverse.to_numpy() >= .5, reloaded.to_numpy() >= .5)
    assert controlled_rows == 8718
    table = pd.read_csv(out/'validation_comparison.csv')
    assert set(table.model) == {*MODES, REFERENCE, 'rank_reference', 'previous_round5_exploration'}
    assert len(table) == 6
    for record in table.to_dict('records'):
        for key, value in independent_metrics(valid.a_won, valid[record['model']]).items():
            close(record[key], value, 1e-12)
        close(record['brier'], np.mean((valid.a_won-valid[record['model']])**2), 1e-12)
        assert record['recommended'] == (record['model'] == selected['recommended'])
    cv = pd.read_csv(out/'temporal_cv.csv')
    assert len(cv) == 12
    for record in cv.to_dict('records'):
        part = oof[oof.season.eq(record['year'])]
        for key, value in independent_metrics(part.a_won, part[record['model']]).items():
            close(record['rows' if key == 'matches' else key], value, 1e-12)
    close(valid.rank_reference, old_valid.rank_reference, 0.)
    close(valid.previous_round5_exploration, old_valid.accuracy_grid_blend, 0.)
    matched = pd.read_csv(out/'matched_controls.csv')
    assert len(matched) == 12
    assert set(zip(matched.candidate, matched.control)) == set(PAIRS)
    for record in matched.to_dict('records'):
        part = valid if record['year'] == 2023 else oof[oof.season.eq(record['year'])]
        a, b = part[record['candidate']], part[record['control']]
        ma, mb = independent_metrics(part.a_won, a), independent_metrics(part.a_won, b)
        assert record['candidate_correct'] == ma['correct'] and record['control_correct'] == mb['correct']
        assert record['net_correct'] == ma['correct']-mb['correct']
        assert record['rows'] == len(part)
        assert record['classifications_changed'] == int(np.count_nonzero((a >= .5) != (b >= .5)))
        close(record['loss_change'], ma['mean_log_loss']-mb['mean_log_loss'], 1e-12)
    summary = json.loads((out/'summary.json').read_text())
    assert summary['recommendation'] == selected['recommended'] and summary['global_fits'] == 12
    assert summary['control_reproduction'] == recorded_controls
    assert summary['rows'] == 2588 and summary['oof_rows'] == 6130 and summary['target_correct'] == 1812
    assert set(summary['matched_intervals']) == {a+'_vs_'+b for a, b in PAIRS}
    for candidate, control in PAIRS:
        saved = summary['matched_intervals'][candidate+'_vs_'+control]
        for loss in (False, True):
            expected = independent_interval(valid, valid[control], valid[candidate], loss=loss)
            observed = saved['log_loss' if loss else 'accuracy']
            errors['interval'] = max(errors['interval'], close(expected['ci95'], observed['ci95'], 1e-12))
            close(expected['mean'], observed['mean_log_loss_reduction' if loss else 'accuracy_improvement'], 1e-12)
    result = dict(status='passed', saved_models_checked=12, model_fits_replayed=0,
        development_rows=36421, oof_rows=6130, validation_rows=2588, old_control_rows_checked=controlled_rows,
        old_control_exactly_equal=errors['old_control'] == 0.,
        original_columns_unchanged=326, new_feature_columns=14, new_feature_rebuild_max_error=feature_error,
        maximum_errors=errors, fit_checks=checks, independent_selection=selected,
        source_sha256=registry['source_sha256'], artifact_sha256=manifest['artifact_sha256'],
        audit_source_sha256=sha256(__file__), audit_tests_sha256=sha256(ROOT/'tests/test_mcp_model_audit_round14.py'),
        feature_oracle_sha256=sha256(ROOT/'scripts/audit_mcp_features_round14.py'), final_test_evaluated=False,
        limits=['All new fields rebuilt independently; the original 326 fields were hash-bound, not rebuilt from raw history.',
            'Saved estimators, transforms and gradients checked without optimization replay.',
            'R4 reference probabilities checked against audited bound artifacts; the three-model inference bundle does not contain a new R4 estimator.',
            'Source publication timing is conditional and provider counters retain documented point-reconstruction discrepancies.',
            'Repeated development gate and 2023 comparisons remain exploratory.'])
    (out/'artifact_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    import argparse
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/round14/models')
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        result = run_audit(args.output)
    print(json.dumps({key: result[key] for key in ('status', 'maximum_errors')}))
