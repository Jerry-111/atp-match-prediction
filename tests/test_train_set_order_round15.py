"""Synthetic/mock Round15 protocol checks. No real source, outcomes or model fit."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from scripts import train_set_order_round15 as runner
from scripts.set_order_features_round15 import (
    FEATURE_NAMES, CONTROL_ODD, REAL_ODD, PSEUDO_ODD,
)


class FakeSetOrderModel:
    """Pickleable deterministic predictor with no labels and no optimizer."""
    estimator_ = SimpleNamespace(n_iter_=np.array([1]))

    def __init__(self, mode, *, offset=0., width=None):
        self.mode = mode
        self.offset = offset
        self.design_width_ = width if width is not None else runner.WIDTHS[mode]

    def predict_proba(self, x):
        if 'a_won' in x:
            raise AssertionError('Frozen inference received a label')
        values = .6 + .001 * (x.elo_k32_diff.to_numpy() - 40.) + self.offset
        if self.mode != runner.MODES[0]:
            values = values + .002 * x[CONTROL_ODD[0]].to_numpy()
        if self.mode == runner.MODES[2]:
            values = values + .003 * x[REAL_ODD[0]].to_numpy()
        if self.mode == runner.MODES[3]:
            values = values + .004 * x[PSEUDO_ODD[0]].to_numpy()
        return values


def base_spec():
    odd = ['elo_k32_diff', 'log_rank_diff'] + [f'old_{i}_diff' for i in range(186)]
    even = [f'old_context_{i}' for i in range(11)]
    return dict(name=runner.BASE, kind='odd_spline', columns=odd+even,
                odd_columns=odd, spline_columns=odd[:9],
                interactions=[[odd[i], even[i % len(even)]] for i in range(14)],
                params={'C': .01, 'shape_weight': .3, 'interaction_weight': .3, 'half_life': 3.})


def gate_fixture(gain=13):
    seasons = np.repeat([2020, 2021, 2022], [1214, 2388, 2528])
    y = np.ones(len(seasons), dtype=int)
    predictions = {n: np.full(len(y), .6) for n in runner.CANDIDATES}
    predictions[runner.MODES[2]][seasons < 2022] = .8
    held = np.flatnonzero(seasons == 2022)
    for values in predictions.values():
        values[held[:1000]] = .4
    predictions[runner.MODES[2]][held[:gain]] = .6
    return y, predictions, seasons


class SpecificationAndSelectionTests(unittest.TestCase):
    def test_four_nested_specs_preserve_old_design_and_add_only_fixed_odd_columns(self):
        base = base_spec(); frozen = deepcopy(base)
        specs = runner.expanded_specs(base)
        self.assertEqual(base, frozen)
        self.assertEqual(tuple(specs), runner.MODES)
        self.assertEqual((len(CONTROL_ODD), len(REAL_ODD), len(PSEUDO_ODD)), (18, 2, 2))
        self.assertEqual(len(FEATURE_NAMES), 22)
        self.assertTrue(all(n.endswith('_diff') for n in FEATURE_NAMES))
        additions = [[], list(CONTROL_ODD), [*CONTROL_ODD, *REAL_ODD], [*CONTROL_ODD, *PSEUDO_ODD]]
        for mode, added, required, odd_count, width in zip(
                runner.MODES, additions, (199, 217, 219, 219), (188, 206, 208, 208), (256, 274, 276, 276)):
            spec = specs[mode]
            self.assertEqual(spec['columns'], base['columns'] + added)
            self.assertEqual(spec['odd_columns'], base['odd_columns'] + added)
            for name in ['interactions', 'spline_columns', 'params', 'kind']:
                self.assertEqual(spec[name], base[name])
            self.assertEqual(len(spec['columns']), required)
            self.assertEqual(len(spec['odd_columns']), odd_count)
            self.assertEqual(odd_count + 6*len(spec['spline_columns']) + len(spec['interactions']), width)
        self.assertFalse(set(REAL_ODD) & set(specs['pseudo_order']['columns']))
        self.assertFalse(set(PSEUDO_ODD) & set(specs['real_order']['columns']))
        specs['real_order']['params']['C'] = 99
        self.assertEqual(specs['original']['params']['C'], .01)
        duplicate = base_spec(); duplicate['columns'].append(CONTROL_ODD[0])
        with self.assertRaises(ValueError):
            runner.expanded_specs(duplicate)

    def test_exact_four_selector_candidates_and_thirteen_integer_correct_gate(self):
        self.assertEqual(tuple(runner.CANDIDATES), (*runner.MODES[:3], runner.REFERENCE))
        for gain, result in [(12, 'retain_round4'), (13, 'adopt_accuracy_model')]:
            y, p, seasons = gate_fixture(gain)
            chosen = runner.choose_procedure(y, p, seasons)
            self.assertEqual(chosen['procedure'], result)
            self.assertEqual(chosen['net_correct'], gain)
            self.assertEqual(chosen['required_net_correct'], 13)
            self.assertEqual(chosen['gate_rows'], 2528)
        y, p, seasons = gate_fixture()
        for excluded in ['pseudo_order', 'rank_reference', 'previous_round5_exploration', 'new_mixture']:
            with self.subTest(excluded=excluded), self.assertRaises(ValueError):
                runner.choose_procedure(y, dict(p, **{excluded: np.full(len(y), .99)}), seasons)
        for removed in runner.CANDIDATES:
            with self.subTest(removed=removed), self.assertRaises(ValueError):
                runner.choose_procedure(y, {n: v for n, v in p.items() if n != removed}, seasons)

    def test_every_full_fold_required_and_2022_cannot_change_early_choice(self):
        y, p, seasons = gate_fixture()
        before = runner.choose_procedure(y, p, seasons)['early_selection']
        p[runner.MODES[0]][seasons == 2022] = .999
        self.assertEqual(runner.choose_procedure(y, p, seasons)['early_selection'], before)
        for year in runner.FOLDS:
            keep = np.ones(len(y), bool); keep[np.flatnonzero(seasons == year)[0]] = False
            with self.subTest(year=year), self.assertRaises(ValueError):
                runner.choose_procedure(y[keep], {n: v[keep] for n, v in p.items()}, seasons[keep])
        changed = seasons.copy(); changed[-1] = 2023
        with self.assertRaises(ValueError):
            runner.choose_procedure(y, p, changed)

    def test_selection_and_gate_have_separate_fixed_loss_guards(self):
        y, p, seasons = gate_fixture()
        held = np.flatnonzero(seasons == 2022)
        p[runner.MODES[2]][held[13:1000]] = .001
        gate = runner.choose_procedure(y, p, seasons)
        self.assertEqual(gate['net_correct'], 13)
        self.assertGreater(gate['candidate_log_loss'], gate['reference_log_loss'] + .005)
        self.assertEqual(gate['procedure'], 'retain_round4')
        labels = np.ones(11, int)
        values = {n: np.r_[np.full(9, .6), .4, .4] for n in runner.CANDIDATES}
        values[runner.MODES[2]] = np.r_[np.full(10, .51), .0001]
        result = runner.select_single(labels, values, np.ones(11, bool))
        self.assertNotIn(runner.MODES[2], result['eligible_models'])

    def test_fixed_point_five_then_loss_then_lexical_tie(self):
        y = np.array([1, 0, 1, 0])
        mask = np.array([True, True, False, False])
        p = {n: np.array([.5, .49, .01, .99]) for n in runner.CANDIDATES}
        result = runner.select_single(y, p, mask)
        self.assertEqual(result['correct'], 2)
        self.assertEqual(result['choice'], min(runner.CANDIDATES))
        p[runner.MODES[1]][:2] = [.7, .3]
        result = runner.select_single(y, p, mask)
        self.assertEqual(result['choice'], runner.MODES[1])
        for values in p.values():
            values[~mask] = .99
        self.assertEqual(runner.select_single(y, p, mask), result)

    def test_invalid_selector_inputs_and_exact_control_guard(self):
        y, p, seasons = gate_fixture()
        for bad in [np.nan, np.inf, -.01, 1.01]:
            changed = {n: v.copy() for n, v in p.items()}; changed[runner.MODES[1]][0] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                runner.choose_procedure(y, changed, seasons)
        for labels, mask in [(y.astype(float)+.1, seasons < 2022),
                             (y, np.zeros(len(y), bool)), (y, np.ones(len(y)-1, bool))]:
            with self.assertRaises(ValueError):
                runner.select_single(labels, p, mask)
        self.assertEqual(runner.check_control([0, 1], [.2, .8], [.2, .8])['max_absolute_error'], 0)
        for current, previous in [([.5], [.5-1e-12]), ([.2+1e-8], [.2]), ([np.nan], [.2])]:
            with self.assertRaises(ValueError):
                runner.check_control([1], current, previous)


def source_fixture(root):
    """Minimal source contract only; no MCP-specific qualification assumptions."""
    source = root/'results/round15'; source.mkdir(parents=True)
    for name in runner.REQUIRED_BINDINGS:
        path = root/name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('synthetic dependency; no empirical source')
    runner.dump_json(source/'source_manifest.json', {'synthetic': True})
    runner.dump_json(source/'source_qualification.json', {'synthetic': True})
    runner.dump_json(source/'feature_artifact_audit.json', {'status': 'passed', 'target_rows': 36421,
        'final_test_evaluated': False, 'final_2024_2025_raw_opened': False})
    pd.DataFrame({'player_id': ['A'], 'opponent_id': ['B']}).to_csv(source/'source_records.csv.gz', index=False)
    protocol = root/'docs/research/round15_set_order_protocol.md'
    runner.dump_json(source/'pre_fit_readiness.json', {
        'empirical_fit_started': False, 'source_admission': True, 'final_test_evaluated': False,
        'readiness': {role: {'ready': True} for role in ['features', 'research', 'audit']},
        'source_sha256': {name: runner.sha256(root/name) for name in runner.REQUIRED_BINDINGS},
        'input_sha256': {str((source/'source_records.csv.gz').relative_to(root)): runner.sha256(source/'source_records.csv.gz')}})
    return source, protocol


class SourceReadinessTests(unittest.TestCase):
    def test_every_readiness_role_hash_seal_and_complete_audit_is_required(self):
        cases = ['source_unready', 'fit_started', 'role_missing', 'role_false', 'extra_role',
                 'code_change', 'audit_failed', 'wrong_cohort', 'manifest_changed',
                 'artifact_changed', 'final_seal_changed', 'empty_bindings', 'empty_artifacts',
                 'audit_final_evaluated', 'audit_raw_opened', 'audit_missing_final', 'audit_missing_raw']
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); source, _ = source_fixture(root)
                runner.verify_readiness(source, root)
                path = source/'pre_fit_readiness.json'; value = json.loads(path.read_text())
                if case == 'source_unready': value['source_admission'] = False
                elif case == 'fit_started': value['empirical_fit_started'] = True
                elif case == 'role_missing': del value['readiness']['audit']
                elif case == 'role_false': value['readiness']['research']['ready'] = False
                elif case == 'extra_role': value['readiness']['unreviewed'] = {'ready': True}
                elif case == 'empty_bindings': value['source_sha256'] = {}
                elif case == 'empty_artifacts': value['input_sha256'] = {}
                elif case == 'final_seal_changed': value['final_test_evaluated'] = True
                elif case == 'code_change': (root/'scripts/set_order_features_round15.py').write_text('changed')
                elif case in ['audit_failed', 'wrong_cohort', 'audit_final_evaluated', 'audit_raw_opened',
                              'audit_missing_final', 'audit_missing_raw']:
                    path = source/'feature_artifact_audit.json'; value = json.loads(path.read_text())
                    if case == 'audit_failed': value['status'] = 'failed'
                    elif case == 'wrong_cohort': value['target_rows'] = 36420
                    elif case == 'audit_final_evaluated': value['final_test_evaluated'] = True
                    elif case == 'audit_raw_opened': value['final_2024_2025_raw_opened'] = True
                    elif case == 'audit_missing_final': del value['final_test_evaluated']
                    else: del value['final_2024_2025_raw_opened']
                elif case == 'manifest_changed':
                    path = source/'source_manifest.json'; value = {'change': True}
                elif case == 'artifact_changed': (source/'source_records.csv.gz').write_bytes(b'changed')
                runner.dump_json(path, value)
                # A freshly bound failed audit must still fail its semantic gate.
                if path.name == 'feature_artifact_audit.json':
                    ready_path = source/'pre_fit_readiness.json'; ready = json.loads(ready_path.read_text())
                    ready['source_sha256'][str(path.relative_to(root))] = runner.sha256(path)
                    runner.dump_json(ready_path, ready)
                with self.assertRaises(ValueError):
                    runner.verify_readiness(source, root)


class SavedInferenceTests(unittest.TestCase):
    def fixture(self):
        old = pd.DataFrame({'elo_k32_diff': [40., 10.], 'irrelevant_diff': [.2, -.2]}, index=[7, 2])
        extra = pd.DataFrame(0., index=old.index, columns=FEATURE_NAMES)
        extra[CONTROL_ODD[0]] = [1., -1.]
        extra[REAL_ODD[0]] = [.2, -.2]
        extra[PSEUDO_ODD[0]] = [.3, -.3]
        bundle = {'old_feature_names': list(old), 'models': {mode: FakeSetOrderModel(mode) for mode in runner.MODES}}
        return old, extra, bundle

    def test_saved_prediction_routes_original_and_extra_without_source_fit_or_labels(self):
        old, extra, bundle = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'frozen.joblib'; joblib.dump(bundle, path)
            with patch.object(runner, 'fit_shared_control', side_effect=AssertionError('No fit')), \
                 patch.object(runner, 'verify_readiness', side_effect=AssertionError('No source read')), \
                 patch.object(runner, 'build_set_order_features', side_effect=AssertionError('No source rebuild')):
                result = runner.predict_set_order(joblib.load(path), old, extra)
        self.assertEqual(list(result), list(runner.MODES))
        self.assertTrue(result.index.equals(old.index))
        np.testing.assert_allclose(result[runner.MODES[0]], [.6, .57], rtol=0, atol=1e-15)
        np.testing.assert_allclose(result[runner.MODES[1]], [.602, .568], rtol=0, atol=1e-15)
        np.testing.assert_allclose(result[runner.MODES[2]], [.6026, .5674], rtol=0, atol=1e-15)
        np.testing.assert_allclose(result[runner.MODES[3]], [.6032, .5668], rtol=0, atol=1e-15)
        old['a_won'] = ['poison', object()]; extra['a_won'] = [object(), 'poison']
        np.testing.assert_array_equal(result, runner.predict_set_order(bundle, old, extra))
        shuffled = runner.predict_set_order(bundle, old.iloc[::-1], extra.iloc[::-1]).loc[old.index]
        batched = pd.concat([runner.predict_set_order(bundle, old.loc[[i]], extra.loc[[i]]) for i in old.index])
        np.testing.assert_array_equal(result, shuffled)
        np.testing.assert_array_equal(result, batched)

    def test_missing_duplicate_nonfinite_misaligned_and_bad_predictions_rejected(self):
        old, extra, bundle = self.fixture()
        for a, b in [(old, extra.iloc[::-1]), (old.iloc[:0], extra.iloc[:0]),
                     (old.drop(columns='elo_k32_diff'), extra),
                     (old.assign(elo_k32_diff=np.nan), extra),
                     (old, extra.drop(columns=FEATURE_NAMES[0])),
                     (old, extra.assign(**{REAL_ODD[0]: np.inf})),
                     (pd.concat([old, old[['elo_k32_diff']]], axis=1), extra)]:
            with self.assertRaises(ValueError):
                runner.predict_set_order(bundle, a, b)
        for bad in [np.nan, -.01, 1.01]:
            models = dict(bundle['models']); models[runner.MODES[0]] = SimpleNamespace(predict_proba=lambda x: np.full(len(x), bad))
            with self.assertRaises(ValueError):
                runner.predict_set_order(dict(bundle, models=models), old, extra)


class RunnerLifecycleTests(unittest.TestCase):
    def inputs(self):
        frames = [pd.DataFrame({'match_id': [f'{year}-synthetic-{i}' for i in range(n)],
                  'season': year, 'tourney_date': f'{year}-06-01',
                  'player_a_id': 'A', 'player_b_id': 'B', 'a_won': 1})
                  for year, n in [(2009, 27703), (2020, 1214), (2021, 2388), (2022, 2528), (2023, 2588)]]
        rows = pd.concat(frames, ignore_index=True)
        spec = base_spec(); names = spec['columns'] + [f'unused_old_{i}' for i in range(127)]
        old = pd.DataFrame(.2, index=rows.index, columns=names); old['elo_k32_diff'] = 40.
        extra = pd.DataFrame(0., index=rows.index, columns=FEATURE_NAMES)
        extra[CONTROL_ODD[0]] = 1.
        extra[REAL_ODD[0]] = .2
        extra[PSEUDO_ODD[0]] = 20.  # Deliberately strongest mock: still never selectable.
        previous = rows[['match_id', 'season', 'a_won']].copy()
        previous[runner.BASE] = .6; previous[runner.REFERENCE] = .55
        previous['rank_reference'] = .52; previous['accuracy_grid_blend'] = .58
        inputs = (rows, old, spec, previous[previous.season.isin(runner.FOLDS)].reset_index(drop=True),
                  previous[previous.season.eq(2023)].reset_index(drop=True), {}, 'synthetic-target-sha')
        return inputs, extra

    def run_mock(self, root, *, bad_control=False, bad_width=False, corrupt_old=False,
                 failed_source=False, mutate_freeze=False, mutate_source=False,
                 misalign_extra=False, mutate_readiness=False, mutate_input=False,
                 misalign_prior=False):
        source, protocol = source_fixture(root); output = root/'models'
        inputs, extra = self.inputs(); calls = []
        if misalign_prior:
            inputs[3].loc[[0, 1], 'match_id'] = inputs[3].loc[[1, 0], 'match_id'].to_numpy()
        original_verify = runner.verify_readiness
        if failed_source:
            path = source/'pre_fit_readiness.json'; value = json.loads(path.read_text())
            value['source_admission'] = False; runner.dump_json(path, value)
        def fit(spec, x, rows):
            index = len(calls); year = (*runner.FOLDS, 2023)[index//4]
            mode = runner.MODES[index % 4]
            self.assertEqual(spec['name'], mode)
            self.assertTrue(rows.season.lt(year).all())
            self.assertTrue(pd.to_datetime(rows.tourney_date).le(pd.Timestamp(year, 6, 1)-pd.Timedelta(days=21)).all())
            self.assertTrue((output/'search_registry.json').exists())
            self.assertEqual((output/'pre2023_freeze.json').exists(), year == 2023)
            np.testing.assert_array_equal(x.loc[:, inputs[1].columns], inputs[1].loc[x.index])
            if year == 2023:
                oof = pd.read_csv(output/'oof_predictions.csv')
                self.assertEqual(oof.groupby('season').size().to_dict(), {2020: 1214, 2021: 2388, 2022: 2528})
                self.assertNotIn(2023, set(oof.season))
                freeze = json.loads((output/'pre2023_freeze.json').read_text())
                self.assertEqual(freeze['frozen_selection_sha256'], runner.sha256(output/'frozen_selection.json'))
                self.assertEqual(freeze['oof_sha256'], runner.sha256(output/'oof_predictions.csv'))
                if mutate_freeze and index == 15:
                    path = output/'frozen_selection.json'; value = json.loads(path.read_text())
                    value['recommendation'] = 'forbidden'; runner.dump_json(path, value)
            if mutate_source and index == 15:
                (root/'scripts/set_order_features_round15.py').write_text('changed after readiness')
            if mutate_readiness and index == 15:
                path = source/'pre_fit_readiness.json'; value = json.loads(path.read_text())
                value['post_freeze_change'] = True; runner.dump_json(path, value)
            if mutate_input and index == 15:
                (source/'source_records.csv.gz').write_bytes(b'changed qualified input')
            calls.append((year, mode, len(rows)))
            return FakeSetOrderModel(mode, offset=.01 if bad_control and index == 0 else 0.,
                                width=999 if bad_width and index == 0 else None)
        def build(query, history):
            self.assertNotIn('a_won', query)
            self.assertTrue(query.index.equals(inputs[0].index))
            result = extra.copy()
            if corrupt_old:
                result['elo_k32_diff'] = -999.
            if misalign_extra:
                result = result.iloc[::-1]
            return result
        self.last_calls = calls
        with ExitStack() as stack:
            for name, value in [('ROOT', root), ('SOURCE_DIR', source), ('PROTOCOL', protocol)]:
                stack.enter_context(patch.object(runner, name, value))
            stack.enter_context(patch('sys.argv', ['runner', '--output', str(output),
                                '--approved-protocol-sha256', runner.sha256(protocol)]))
            stack.enter_context(patch.object(runner, 'verify_readiness', side_effect=lambda: original_verify(source, root)))
            stack.enter_context(patch.object(runner, 'load_inputs', return_value=inputs))
            stack.enter_context(patch.object(runner, 'build_set_order_features', side_effect=build))
            stack.enter_context(patch.object(runner, 'fit_shared_control', side_effect=fit))
            stack.enter_context(patch.object(runner, 'accuracy_interval', return_value={'synthetic': True}))
            stack.enter_context(patch.object(runner, 'cluster_interval', return_value={'synthetic': True}))
            stack.enter_context(redirect_stdout(io.StringIO()))
            runner.main()
        return output, inputs, extra, calls

    def test_all_sixteen_mock_fits_freeze_before_2023_and_reload_full_cohort(self):
        with tempfile.TemporaryDirectory() as directory:
            output, inputs, extra, calls = self.run_mock(Path(directory))
            self.assertEqual([(year, mode) for year, mode, _ in calls],
                             [(year, mode) for year in (*runner.FOLDS, 2023) for mode in runner.MODES])
            self.assertEqual(calls[-1][2], 33833)
            valid = pd.read_csv(output/'validation_predictions.csv')
            self.assertEqual(len(valid), 2588)
            self.assertEqual(len(pd.read_csv(output/'oof_predictions.csv')), 6130)
            self.assertEqual(len(pd.read_csv(output/'fit_populations.csv')), 16)
            self.assertEqual(len(pd.read_csv(output/'temporal_cv.csv')), 15)
            self.assertEqual(len(pd.read_csv(output/'matched_controls.csv')), 20)
            bundle = joblib.load(output/'frozen_models.joblib')
            self.assertEqual(bundle['frozen']['recommendation'], runner.REFERENCE)
            # The fake pseudo predictor has the lowest loss. Its deliberately
            # superior mock result still cannot change either deployable choice.
            self.assertTrue((valid['pseudo_order'] > valid['real_order']).all())
            frozen = bundle['frozen']
            self.assertEqual(frozen['procedure_gate']['early_selection']['choice'], 'real_order')
            self.assertEqual(frozen['pooled_selection']['choice'], 'real_order')
            self.assertNotIn('pseudo_order', frozen['pooled_selection']['eligible_models'])
            self.assertEqual(bundle['frozen_selection_sha256'], runner.sha256(output/'frozen_selection.json'))
            rows, original = inputs[:2]; mask = rows.season.eq(2023)
            saved = np.load(output/'set_order_features.npz', allow_pickle=False)
            np.testing.assert_array_equal(saved['match_id'], rows.match_id)
            np.testing.assert_array_equal(saved['values'], extra)
            self.assertEqual(saved['columns'].tolist(), list(FEATURE_NAMES))
            with patch.object(runner, 'fit_shared_control', side_effect=AssertionError('No fit')):
                result = runner.predict_set_order(bundle, original.loc[mask], extra.loc[mask])
            np.testing.assert_allclose(result, valid[list(result)], rtol=0, atol=1e-16)
            registry = json.loads((output/'search_registry.json').read_text())
            self.assertEqual(registry['global_fits'], 16)
            self.assertEqual(registry['candidates'], list(runner.CANDIDATES))
            self.assertEqual(len(registry['old_feature_names']), 326)
            self.assertEqual(len(registry['new_feature_names']), 22)
            self.assertFalse(registry['final_test_evaluated'])
            self.assertFalse(registry['pseudo_used_for_selection'])
            self.assertEqual(registry['report_only_negative_control'], 'pseudo_order')
            checks = json.loads((output/'control_reproduction.json').read_text())
            self.assertEqual(sum(v['rows'] for v in checks.values()), 8718)
            self.assertTrue(all(v['max_absolute_error'] == 0 and v['classification_changes'] == 0 for v in checks.values()))
            manifest = json.loads((output/'run_manifest.json').read_text())['artifact_sha256']
            for name in ['frozen_models.joblib', 'set_order_features.npz', 'validation_predictions.csv', 'frozen_selection.json']:
                self.assertEqual(manifest[name], runner.sha256(output/name))
            paths = []
            for name, matrix in [('old', original), ('set_order', extra)]:
                query = matrix.loc[mask].head(2).copy()
                query.insert(0, 'match_id', rows.loc[mask, 'match_id'].head(2).to_numpy())
                query['a_won'] = ['UNREADABLE', 'NOT_A_LABEL']
                path = output/f'query_{name}.csv'; query.to_csv(path, index=False); paths.append(path)
            with patch('sys.argv', ['runner', '--output', str(output), '--predict-features', str(paths[0]),
                                   '--predict-order-features', str(paths[1])]), \
                 patch.object(runner, 'fit_shared_control', side_effect=AssertionError('CLI cannot fit')), \
                 patch.object(runner, 'verify_readiness', side_effect=AssertionError('CLI cannot read sources')), \
                 patch.object(runner, 'load_inputs', side_effect=AssertionError('CLI cannot read labels')):
                runner.main()
            inference = pd.read_csv(output/'inference_predictions.csv')
            self.assertEqual(inference.match_id.tolist(), rows.loc[mask, 'match_id'].head(2).tolist())
            np.testing.assert_allclose(inference[list(result)], result.head(2), rtol=0, atol=1e-16)

    def test_source_failure_or_old_column_collision_prevents_all_fits(self):
        for kwargs in [{'failed_source': True}, {'corrupt_old': True}, {'misalign_extra': True},
                       {'misalign_prior': True}]:
            with self.subTest(kwargs=kwargs), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    self.run_mock(Path(directory), **kwargs)
                self.assertEqual(self.last_calls, [])

    def test_control_failure_or_width_mismatch_stops_before_extra_structure(self):
        for kwargs in [{'bad_control': True}, {'bad_width': True}]:
            with self.subTest(kwargs=kwargs), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    self.run_mock(Path(directory), **kwargs)
                self.assertEqual(len(self.last_calls), 1)
                self.assertFalse((Path(directory)/'models/frozen_models.joblib').exists())

    def test_frozen_choice_and_source_changes_fail_closed(self):
        for kwargs, forbidden in [({'mutate_freeze': True}, 'validation_predictions.csv'),
                                  ({'mutate_source': True}, 'run_manifest.json'),
                                  ({'mutate_input': True}, 'run_manifest.json'),
                                  ({'mutate_readiness': True}, 'run_manifest.json')]:
            with self.subTest(kwargs=kwargs), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    self.run_mock(Path(directory), **kwargs)
                self.assertFalse((Path(directory)/'models'/forbidden).exists())

    def test_cli_protocol_hash_empty_output_and_paired_inference_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); protocol = root/'protocol.md'; protocol.write_text('synthetic')
            output = root/'models'
            for extra in [[], ['--approved-protocol-sha256', 'wrong']]:
                with patch.object(runner, 'PROTOCOL', protocol), \
                     patch('sys.argv', ['runner', '--output', str(output), *extra]), \
                     patch.object(runner, 'verify_readiness') as verify, redirect_stderr(io.StringIO()), \
                     self.assertRaises(SystemExit):
                    runner.main()
                verify.assert_not_called(); self.assertFalse(output.exists())
            output.mkdir(); (output/'preserve').write_text('existing frozen run')
            with patch.object(runner, 'PROTOCOL', protocol), \
                 patch('sys.argv', ['runner', '--output', str(output), '--approved-protocol-sha256', runner.sha256(protocol)]), \
                 patch.object(runner, 'verify_readiness') as verify, redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.main()
            verify.assert_not_called(); self.assertEqual((output/'preserve').read_text(), 'existing frozen run')
            for flag in ['--predict-features', '--predict-order-features']:
                with patch('sys.argv', ['runner', flag, 'must-not-open.csv']), \
                     patch.object(runner.pd, 'read_csv') as read, redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    runner.main()
                read.assert_not_called()

    def test_cli_inference_rejects_misaligned_and_duplicate_ids_before_loading_model(self):
        for ids in [['b', 'a'], ['a', 'a']]:
            old = pd.DataFrame({'match_id': ['a', 'b']}); new = pd.DataFrame({'match_id': ids})
            if ids[0] == ids[1]: old['match_id'] = ids
            with patch('sys.argv', ['runner', '--predict-features', 'old.csv', '--predict-order-features', 'new.csv']), \
                 patch.object(runner.pd, 'read_csv', side_effect=[old, new]), patch.object(runner.joblib, 'load') as load, \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.main()
            load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
