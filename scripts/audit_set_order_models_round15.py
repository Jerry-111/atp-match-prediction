"""Independent Round 15 saved-model, selection and feature audit; no fitting.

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
MODES = ('original', 'unordered', 'real_order', 'pseudo_order')
CANDIDATES = (*MODES[:3], 'previous_probability_recommendation')
REFERENCE = 'previous_probability_recommendation'
BASE = 'all_inputs_spline_C0.01'
from scripts.audit_set_order_features_round15 import (
    CONTROL_COLUMNS, REAL_COLUMNS, PSEUDO_COLUMNS, FEATURE_NAMES,
)
NEW_FIELDS = FEATURE_NAMES
PAIRS = (('unordered', 'original'), ('real_order', 'unordered'),
         ('pseudo_order', 'unordered'), ('real_order', 'pseudo_order'),
         ('real_order', 'original'))
REQUIRED_SOURCE_BINDINGS = (
    'docs/research/round15_set_order_protocol.md',
    'docs/research/round15_decisions.md', 'docs/research/round15_set_order_evidence.md',
    'scripts/train_set_order_round15.py', 'scripts/set_order_features_round15.py',
    'scripts/set_order_source_round15.py', 'scripts/audit_set_order_features_round15.py',
    'scripts/audit_set_order_models_round15.py', 'scripts/round2_learning.py',
    'scripts/residual_state_round12.py', 'scripts/train_residual_state_round12.py',
    'scripts/train_models.py', 'scripts/train_round5.py',
    'scripts/train_distillation_round7.py', 'scripts/metrics.py',
    'scripts/advanced_features.py', 'scripts/baseline.py', 'scripts/multilevel_features.py',
    'scripts/model_event_metadata.py', 'scripts/paper_margin_features.py', 'scripts/serve_features.py',
    'data-manifest.json', 'history-manifest.json', 'requirements-modeling.txt',
    'results/round15/source_manifest.json', 'results/round15/source_qualification.json',
    'results/round15/feature_artifact_audit.json',
)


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
    """Independently construct exactly four nested structures and no new context."""
    result = {}
    for mode in MODES:
        spec = deepcopy(base)
        spec['name'] = mode
        added = [] if mode == 'original' else list(CONTROL_COLUMNS)
        if mode == 'real_order':
            added += list(REAL_COLUMNS)
        elif mode == 'pseudo_order':
            added += list(PSEUDO_COLUMNS)
        spec['columns'].extend(added)
        spec['odd_columns'].extend(added)
        if len(set(spec['columns'])) != len(spec['columns']):
            raise ValueError('Old/new model input collision')
        result[mode] = spec
    return result


def verify_matrices(old, extra, full):
    if (old.shape[1] != 326 or list(extra) != list(NEW_FIELDS)
            or not old.index.equals(extra.index) or not old.index.equals(full.index)
            or list(full) != [*old, *NEW_FIELDS] or full.columns.duplicated().any()
            or old.index.duplicated().any()):
        raise ValueError('Exact aligned 326+22 input layout required')
    if not np.isfinite(full.to_numpy(dtype=float)).all():
        raise ValueError('Finite model inputs required')
    np.testing.assert_array_equal(old, full.loc[:, old.columns])
    np.testing.assert_array_equal(extra, full.loc[:, NEW_FIELDS])


def verify_source_bindings(registry, source_dir, root):
    """Independently check the reviewed code and qualified-input byte contract."""
    source_dir, root = Path(source_dir), Path(root)
    bindings = {'source_readiness_sha256': 'pre_fit_readiness.json',
        'source_manifest_sha256': 'source_manifest.json',
        'source_qualification_sha256': 'source_qualification.json',
        'source_feature_audit_sha256': 'feature_artifact_audit.json'}
    for key, filename in bindings.items():
        if registry[key] != sha256(source_dir/filename):
            raise AssertionError('Source artifact changed: '+filename)
    readiness = json.loads((source_dir/'pre_fit_readiness.json').read_text())
    if (readiness.get('empirical_fit_started') is not False
            or readiness.get('source_admission') is not True
            or readiness.get('final_test_evaluated') is not False
            or set(readiness.get('readiness', {})) != {'features', 'research', 'audit'}
            or any(item.get('ready') is not True for item in readiness['readiness'].values())):
        raise AssertionError('Three explicit pre-fit acknowledgements and sealed final years required')
    if (not set(REQUIRED_SOURCE_BINDINGS).issubset(registry.get('source_sha256', {}))
            or readiness.get('source_sha256') != registry.get('source_sha256')):
        raise AssertionError('Reviewed source bindings are missing or inconsistent')
    required_input = str((source_dir/'source_records.csv.gz').relative_to(root))
    if (required_input not in registry.get('input_sha256', {})
            or readiness.get('input_sha256') != registry.get('input_sha256')):
        raise AssertionError('Qualified source input bindings are missing or inconsistent')
    for group in ('source_sha256', 'input_sha256'):
        for path, digest in registry[group].items():
            if sha256(root/path) != digest:
                raise AssertionError('Reviewed bytes changed: '+path)
    feature_audit = json.loads((source_dir/'feature_artifact_audit.json').read_text())
    if (feature_audit.get('status') != 'passed' or feature_audit.get('target_rows') != 36421
            or feature_audit.get('final_test_evaluated') is not False
            or feature_audit.get('final_2024_2025_raw_opened') is not False):
        raise AssertionError('Full source/feature audit and final seal required')
    return readiness


def verify_prediction_schema(rows, oof, valid):
    """Five OOF and seven final probability columns, in addition to old metadata."""
    for frame, names, years, count in (
            (oof, (*MODES, REFERENCE), (2020, 2021, 2022), 6130),
            (valid, (*MODES, REFERENCE, 'rank_reference', 'previous_round5_exploration'), (2023,), 2588)):
        if (frame.columns.duplicated().any() or list(frame) != [*rows.columns, *names]
                or frame.match_id.duplicated().any() or len(frame) != count):
            raise AssertionError('Exact complete prediction cohort and probability schema required')
        expected = rows.loc[rows.season.isin(years), ['match_id', 'season', 'a_won']].reset_index(drop=True)
        if not expected.equals(frame[['match_id', 'season', 'a_won']].reset_index(drop=True)):
            raise AssertionError('Prediction identities, years or labels changed')


def independent_selection(rows, predictions):
    names = CANDIDATES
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
    from scripts.train_set_order_round15 import predict_set_order
    from scripts.audit_set_order_features_round15 import independent_features

    out = Path(out)
    registry = json.loads((out/'search_registry.json').read_text())
    manifest = json.loads((out/'run_manifest.json').read_text())
    for name, digest in manifest['artifact_sha256'].items():
        assert sha256(out/name) == digest, name
    for name, digest in registry['previous_artifact_sha256'].items():
        assert sha256(ROOT/'results/round5'/name) == digest, name
    source_dir = ROOT/'results/round15'
    verify_source_bindings(registry, source_dir, ROOT)
    assert registry['protocol_sha256'] == registry['source_sha256']['docs/research/round15_set_order_protocol.md']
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
    assert registry['global_fits'] == 16 and registry['candidates'] == list(CANDIDATES)
    assert registry['modes'] == list(MODES) and registry['folds'] == [2020, 2021, 2022]
    assert registry['decision_threshold'] == .5 and registry['final_test_evaluated'] is False
    assert registry['pseudo_used_for_selection'] is False and registry['report_only_negative_control'] == 'pseudo_order'
    history = pd.read_csv(source_dir/'source_records.csv.gz', keep_default_na=False,
                          dtype={'player_id': str, 'opponent_id': str}, float_precision='round_trip')
    rebuilt = independent_features(rows.drop(columns='a_won'), history)
    stored = np.load(out/'set_order_features.npz', allow_pickle=False)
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
    verify_prediction_schema(rows, oof, valid)
    selected = independent_selection(oof, oof[list(CANDIDATES)])
    frozen = json.loads((out/'frozen_selection.json').read_text())
    assert frozen['decision_threshold'] == .5 and frozen['selection_before_2023'] is True
    assert frozen['final_test_evaluated'] is False
    gate = frozen['procedure_gate']
    assert gate['early_selection']['choice'] == selected['early_selected']
    assert gate['early_selection']['eligible_models'] == selected['early_eligible']
    assert gate['net_correct'] == selected['net_correct'] and gate['required_net_correct'] == 13
    assert gate['gate_season'] == 2022 and gate['gate_rows'] == 2528
    assert gate['allowed_loss_increase'] == .005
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
    assert len(populations) == 16
    for year in (2020, 2021, 2022, 2023):
        bundle = joblib.load(out/f'model_{year}.joblib')
        assert bundle['registry'] == registry and bundle['year'] == year
        assert bundle['specs'] == specs and set(bundle['models']) == set(MODES)
        assert bundle['old_feature_names'] == list(base) and bundle['new_feature_names'] == list(NEW_FIELDS)
        assert bundle['frozen'] == (frozen if year == 2023 else None)
        assert bundle['frozen_selection_sha256'] == (freeze['frozen_selection_sha256'] if year == 2023 else None)
        fit, cutoff = independent_outer_indices(rows, year)
        query = rows.season.eq(year)
        assert bundle['training_match_ids'] == rows.loc[fit, 'match_id'].tolist()
        saved = valid if year == 2023 else oof[oof.season.eq(year)]
        previous = old_valid if year == 2023 else old_oof[old_oof.season.eq(year)]
        assert saved.match_id.tolist() == previous.match_id.tolist()
        reloaded = predict_set_order(bundle, base.loc[query], extra.loc[query])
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
            for key in ('year', 'registry', 'specs', 'old_feature_names', 'new_feature_names', 'training_match_ids'):
                assert final[key] == bundle[key]
            close(reloaded, predict_set_order(final, base.loc[query], extra.loc[query]), 0.)
        for mode, width in zip(MODES, (256, 274, 276, 276)):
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
        new_swap.loc[:, list(NEW_FIELDS)] *= -1
        swapped = predict_set_order(bundle, old_swap, new_swap)
        errors['symmetry'] = max(errors['symmetry'], close(reloaded+swapped, np.ones(reloaded.shape)))
        ix = np.flatnonzero(query)
        chunks = pd.concat([predict_set_order(bundle, base.iloc[j], extra.iloc[j]) for j in np.array_split(ix, 4)])
        reverse = predict_set_order(bundle, base.loc[query].iloc[::-1], extra.loc[query].iloc[::-1]).iloc[::-1]
        errors['batching'] = max(errors['batching'], close(chunks, reloaded))
        errors['permutation'] = max(errors['permutation'], close(reverse, reloaded))
        np.testing.assert_array_equal(chunks.to_numpy() >= .5, reloaded.to_numpy() >= .5)
        np.testing.assert_array_equal(reverse.to_numpy() >= .5, reloaded.to_numpy() >= .5)
    assert controlled_rows == 8718
    table = pd.read_csv(out/'validation_comparison.csv')
    assert set(table.model) == {*MODES, REFERENCE, 'rank_reference', 'previous_round5_exploration'}
    assert len(table) == 7
    for record in table.to_dict('records'):
        for key, value in independent_metrics(valid.a_won, valid[record['model']]).items():
            close(record[key], value, 1e-12)
        close(record['brier'], np.mean((valid.a_won-valid[record['model']])**2), 1e-12)
        assert record['recommended'] == (record['model'] == selected['recommended'])
    cv = pd.read_csv(out/'temporal_cv.csv')
    assert len(cv) == 15
    assert not cv.duplicated(['year', 'model']).any()
    assert set(zip(cv.year, cv.model)) == {(year, name) for year in (2020, 2021, 2022) for name in (*MODES, REFERENCE)}
    for record in cv.to_dict('records'):
        part = oof[oof.season.eq(record['year'])]
        for key, value in independent_metrics(part.a_won, part[record['model']]).items():
            close(record['rows' if key == 'matches' else key], value, 1e-12)
    close(valid.rank_reference, old_valid.rank_reference, 0.)
    close(valid.previous_round5_exploration, old_valid.accuracy_grid_blend, 0.)
    matched = pd.read_csv(out/'matched_controls.csv')
    assert len(matched) == 20
    assert set(zip(matched.candidate, matched.control)) == set(PAIRS)
    assert not matched.duplicated(['year', 'candidate', 'control']).any()
    assert set(zip(matched.year, matched.candidate, matched.control)) == {
        (year, a, b) for year in (2020, 2021, 2022, 2023) for a, b in PAIRS}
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
    assert summary['recommendation'] == selected['recommended'] and summary['global_fits'] == 16
    assert summary['control_reproduction'] == recorded_controls
    assert summary['rows'] == 2588 and summary['oof_rows'] == 6130 and summary['target_correct'] == 1812
    assert summary['final_test_evaluated'] is False and summary['pseudo_used_for_selection'] is False
    assert set(summary['matched_intervals']) == {a+'_vs_'+b for a, b in PAIRS}
    for candidate, control in PAIRS:
        saved = summary['matched_intervals'][candidate+'_vs_'+control]
        assert set(saved) == {'accuracy', 'log_loss'}
        for loss in (False, True):
            expected = independent_interval(valid, valid[control], valid[candidate], loss=loss)
            observed = saved['log_loss' if loss else 'accuracy']
            errors['interval'] = max(errors['interval'], close(expected['ci95'], observed['ci95'], 1e-12))
            close(expected['mean'], observed['mean_log_loss_reduction' if loss else 'accuracy_improvement'], 1e-12)
    result = dict(status='passed', saved_models_checked=16, model_fits_replayed=0,
        development_rows=36421, oof_rows=6130, validation_rows=2588, old_control_rows_checked=controlled_rows,
        old_control_exactly_equal=errors['old_control'] == 0.,
        original_columns_unchanged=326, new_feature_columns=22, new_feature_rebuild_max_error=feature_error,
        maximum_errors=errors, fit_checks=checks, independent_selection=selected,
        source_sha256=registry['source_sha256'], input_sha256=registry['input_sha256'],
        artifact_sha256=manifest['artifact_sha256'],
        audit_source_sha256=sha256(__file__), audit_tests_sha256=sha256(ROOT/'tests/test_set_order_model_audit_round15.py'),
        feature_oracle_sha256=sha256(ROOT/'scripts/audit_set_order_features_round15.py'), final_test_evaluated=False,
        limits=['All new fields rebuilt independently; the original 326 fields were hash-bound, not rebuilt from raw history.',
            'Saved estimators, transforms and gradients checked without optimization replay.',
            'R4 reference probabilities checked against audited bound artifacts; the four-model inference bundle does not contain a new R4 estimator.',
            'Source scores use the existing nominal-date T-21 convention; set-path descriptors do not identify causal momentum or fully control game/point quality.',
            'Repeated development gate and 2023 comparisons remain exploratory.'])
    (out/'artifact_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    import argparse
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/round15/models')
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        result = run_audit(args.output)
    print(json.dumps({key: result[key] for key in ('status', 'maximum_errors')}))
