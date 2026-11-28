"""Synthetic/mock R13 selection, lineage, freeze and saved inference checks.

No empirical input is opened and no estimator is fitted. The mocked full OOF
denominators deliberately retain the original 1,214/2,388/2,528/2,588 sizes.
"""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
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

from scripts import train_round_order_round13 as runner
from scripts.round_order_features_round13 import CORE_ELO_COLUMNS, REPLACED_COLUMNS


class FakePairedModel:
    """Pickleable deterministic predictor; no training or cached labels."""
    design_width_ = 256
    estimator_ = SimpleNamespace(n_iter_=np.array([1]))

    def __init__(self, offset=0.):
        self.offset = offset

    def predict_proba(self, x):
        return .6 + .001*(x.elo_k32_diff.to_numpy()-40.) + self.offset


def gate_example(gain=13):
    seasons = np.repeat([2020, 2021, 2022], [1214, 2388, 2528])
    y = np.ones(len(seasons), dtype=int)
    p = {name: np.full(len(y), .6) for name in runner.CANDIDATES}
    p[runner.MODES[1]][seasons < 2022] = .8
    held = np.flatnonzero(seasons == 2022)
    for values in p.values():
        values[held[:1000]] = .4
    p[runner.MODES[1]][held[:gain]] = .6
    return y, p, seasons


class SelectionTests(unittest.TestCase):
    def test_exact_three_candidates_exclude_both_raw_descriptive_models(self):
        self.assertEqual(tuple(runner.CANDIDATES), (*runner.MODES, runner.REFERENCE))
        y, p, seasons = gate_example()
        for raw in ['raw_k32_'+mode for mode in runner.MODES]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                runner.select_single(y, dict(p, **{raw: np.ones(len(y))}), seasons < 2022)
        for removed in runner.CANDIDATES:
            with self.subTest(removed=removed), self.assertRaises(ValueError):
                runner.select_single(y, {n:v for n,v in p.items() if n != removed}, seasons < 2022)

    def test_gate_requires_thirteen_integer_correct_and_the_loss_guard(self):
        for gain, expected in [(12, 'retain_round4'), (13, 'adopt_accuracy_model')]:
            y, p, seasons = gate_example(gain)
            result = runner.choose_procedure(y, p, seasons)
            self.assertEqual(result['procedure'], expected)
            self.assertEqual(result['net_correct'], gain)
            self.assertEqual(result['required_net_correct'], 13)
            self.assertEqual(result['gate_rows'], 2528)
        y, p, seasons = gate_example()
        held = np.flatnonzero(seasons == 2022)
        p[runner.MODES[1]][held[13:1000]] = .001
        result = runner.choose_procedure(y, p, seasons)
        self.assertEqual(result['net_correct'], 13)
        self.assertGreater(result['candidate_log_loss'], result['reference_log_loss']+.005)
        self.assertEqual(result['procedure'], 'retain_round4')

    def test_2022_cannot_change_early_choice_and_every_fold_size_is_required(self):
        y, p, seasons = gate_example()
        before = runner.choose_procedure(y, p, seasons)['early_selection']
        p[runner.MODES[0]][seasons == 2022] = .999
        self.assertEqual(runner.choose_procedure(y, p, seasons)['early_selection'], before)
        for year in runner.FOLDS:
            keep = np.ones(len(y), bool); keep[np.flatnonzero(seasons == year)[0]] = False
            with self.subTest(year=year), self.assertRaises(ValueError):
                runner.choose_procedure(y[keep], {n:v[keep] for n,v in p.items()}, seasons[keep])
        wrong = seasons.copy(); wrong[-1] = 2023
        with self.assertRaises(ValueError):
            runner.choose_procedure(y, p, wrong)

    def test_fixed_half_threshold_loss_then_lexicographic_ties(self):
        y = np.array([1, 0, 1, 1])
        p = {n:np.array([.5, .49, .01, .01]) for n in runner.CANDIDATES}
        mask = np.array([True, True, False, False])
        selected = runner.select_single(y, p, mask)
        self.assertEqual(selected['correct'], 2)
        self.assertEqual(selected['choice'], min(runner.CANDIDATES))
        p[runner.MODES[1]][:2] = [.7, .3]
        self.assertEqual(runner.select_single(y, p, mask)['choice'], runner.MODES[1])
        before = runner.select_single(y, p, mask)
        for v in p.values():
            v[~mask] = .99
        self.assertEqual(runner.select_single(y, p, mask), before)

    def test_accuracy_winner_can_be_excluded_by_selection_loss_guard(self):
        y = np.ones(11, int)
        p = {n:np.r_[np.full(9, .6), .4, .4] for n in runner.CANDIDATES}
        p[runner.MODES[1]] = np.r_[np.full(10, .51), .0001]
        selected = runner.select_single(y, p, np.ones(len(y), bool))
        self.assertNotIn(runner.MODES[1], selected['eligible_models'])
        self.assertNotEqual(selected['choice'], runner.MODES[1])

    def test_bad_probabilities_labels_and_shapes_fail_closed(self):
        y, p, seasons = gate_example()
        for bad in [np.nan, np.inf, -.01, 1.01]:
            changed = {n:v.copy() for n,v in p.items()}; changed[runner.MODES[0]][0] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                runner.choose_procedure(y, changed, seasons)
        for labels, mask in [(y.astype(float)+.1, seasons < 2022),
                             (y, np.zeros(len(y), bool)), (y, np.ones(len(y)-1, bool))]:
            with self.assertRaises(ValueError):
                runner.select_single(labels, p, mask)


class InferenceTests(unittest.TestCase):
    def fixture(self):
        x = pd.DataFrame({'elo_k32_diff': [40., 10.], 'unaffected_diff': [.2, -.2]}, index=[7, 2])
        z = x.copy(); z.elo_k32_diff += 8
        bundle = dict(feature_names=list(x), models={mode:FakePairedModel() for mode in runner.MODES})
        return x, z, bundle

    def test_two_matrices_route_to_their_models_and_raw_controls_survive_reload(self):
        x, z, bundle = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'saved.joblib'; joblib.dump(bundle, path)
            with patch.object(runner, 'fit_shared_control', side_effect=AssertionError('No fit')):
                p = runner.predict_round_order(joblib.load(path), x, z)
        self.assertTrue(p.index.equals(x.index))
        self.assertEqual(set(p), {*runner.MODES, *['raw_k32_'+m for m in runner.MODES]})
        np.testing.assert_array_equal(p[runner.MODES[0]], [.6, .57])
        np.testing.assert_allclose(p[runner.MODES[1]], [.608, .578], rtol=0, atol=1e-15)
        for mode, values in zip(runner.MODES, (x, z)):
            expected = 1/(1+10**(-values.elo_k32_diff.to_numpy()/400))
            np.testing.assert_array_equal(p['raw_k32_'+mode], expected)
        # Extras may be present in a CSV but are not passed to a frozen learner.
        x['a_won'] = ['poison', object()]; z['a_won'] = [object(), 'poison']
        np.testing.assert_array_equal(p, runner.predict_round_order(bundle, x, z))

    def test_misalignment_missing_nonfinite_and_bad_saved_predictions_rejected(self):
        x, z, bundle = self.fixture()
        invalid = [(x, z.iloc[::-1]), (x.iloc[:0], z.iloc[:0]),
                   (x.drop(columns='elo_k32_diff'), z),
                   (x.assign(elo_k32_diff=np.nan), z),
                   (pd.concat([x, x[['elo_k32_diff']]], axis=1), z)]
        for old, new in invalid:
            with self.assertRaises(ValueError):
                runner.predict_round_order(bundle, old, new)
        for value in [np.nan, -.1, 1.1]:
            bad = dict(bundle, models=dict(bundle['models']))
            bad['models'][runner.MODES[0]] = SimpleNamespace(predict_proba=lambda f:np.full(len(f), value))
            with self.assertRaises(ValueError):
                runner.predict_round_order(bad, x, z)

    def test_original_control_guard_keeps_probability_and_class_requirements(self):
        self.assertEqual(runner.check_control([0, 1], [.2, .8], [.2, .8])['max_absolute_error'], 0)
        for y, p, old in [([1], [.5], [.5-1e-12]), ([0], [.2+1e-8], [.2]),
                           ([0], [np.nan], [.2]), ([0], [.2], [np.inf])]:
            with self.assertRaises(ValueError):
                runner.check_control(y, p, old)


class RunnerLifecycleTests(unittest.TestCase):
    def setup_root(self, root):
        names = ['scripts/train_round_order_round13.py', 'scripts/round_order_features_round13.py',
                 'scripts/advanced_features.py', 'scripts/round2_learning.py',
                 'scripts/residual_state_round12.py', 'scripts/train_residual_state_round12.py',
                 'scripts/train_models.py', 'scripts/train_round5.py', 'scripts/metrics.py',
                 'scripts/multilevel_features.py', 'scripts/train_distillation_round7.py']
        for name in names:
            path = root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('synthetic dependency')
        protocol = root/'docs/research/round13_ordering_protocol.md'
        protocol.parent.mkdir(parents=True); protocol.write_text('synthetic frozen protocol')
        inventory = root/'data/processed/mens_singles_2006_2025.csv'
        inventory.parent.mkdir(parents=True); inventory.write_text('synthetic metadata; never parsed')
        registry = root/'results/round5/search_registry.json'; registry.parent.mkdir(parents=True)
        registry.write_text(json.dumps({'inventory_sha256':runner.sha256(inventory)}))
        return protocol

    def inputs(self):
        parts = []
        for year, n in [(2009, 2), (2020, 1214), (2021, 2388), (2022, 2528), (2023, 2588)]:
            parts.append(pd.DataFrame(dict(match_id=[f'{year}-synthetic:{i}' for i in range(n)],
                season=year, tourney_date=f'{year}-06-01', player_a_id='A', player_b_id='B', a_won=1)))
        rows = pd.concat(parts, ignore_index=True)
        columns = [*CORE_ELO_COLUMNS, *[f'independent_advanced_{i}_diff' for i in range(55)]]
        old = pd.DataFrame(np.full((len(rows), 75), .2), columns=columns)
        old['elo_k32_diff'] = 40.
        new = old.copy(); new.loc[:, list(CORE_ELO_COLUMNS)] += .125
        new['elo_k32_diff'] = 48.
        extra = pd.DataFrame(np.zeros((len(rows), 251)), columns=[f'other_{i}_diff' for i in range(249)]+
                             ['format_best_of_five', 'format_elo_diff'])
        x = pd.concat([old, extra], axis=1)
        x['format_best_of_five'] = np.arange(len(x)) % 2
        x['format_elo_diff'] = x.format_best_of_five*x.elo_k32_diff
        previous = rows[['match_id', 'season', 'a_won']].copy()
        previous[runner.REFERENCE] = .55; previous[runner.BASE] = .6
        previous['rank_reference'] = .52; previous['accuracy_grid_blend'] = .58
        inputs = (rows, x, {'name':'synthetic_spec'},
                  previous[previous.season.isin(runner.FOLDS)].reset_index(drop=True),
                  previous[previous.season.eq(2023)].reset_index(drop=True), {}, 'synthetic-target-hash')
        return inputs, old, new

    def run_mock(self, root, *, bad_control=False, mutate_freeze=False, mutate_source=False,
                 corrupt_independent=False, inventory_mismatch=False):
        protocol = self.setup_root(root); output = root/'output'
        inputs, old, new = self.inputs()
        calls = []
        def fit(spec, x, rows):
            index = len(calls); year = (*runner.FOLDS, 2023)[index//2]
            mode = runner.MODES[index % 2]
            self.assertTrue(rows.season.lt(year).all())
            self.assertTrue(pd.to_datetime(rows.tourney_date).le(pd.Timestamp(year, 6, 1)-pd.Timedelta(days=21)).all())
            self.assertTrue((output/'search_registry.json').exists())
            self.assertEqual((output/'pre2023_freeze.json').exists(), year == 2023)
            if year == 2023:
                oof = pd.read_csv(output/'oof_predictions.csv')
                self.assertEqual(oof.groupby('season').size().to_dict(), {2020:1214, 2021:2388, 2022:2528})
                self.assertNotIn(2023, set(oof.season))
                if mutate_freeze:
                    p = output/'frozen_selection.json'; state = json.loads(p.read_text())
                    state['recommendation'] = 'forbidden-postfreeze-change'; p.write_text(json.dumps(state))
            if mutate_source and index == 7:
                (root/'scripts/advanced_features.py').write_text('source changed after fit freeze')
            calls.append((year, mode, len(rows)))
            return FakePairedModel(offset=.01 if bad_control and index == 0 else 0)
        def build(targets, inventory, *, mode):
            self.assertNotIn('a_won', targets)
            self.assertTrue(targets.index.equals(inputs[0].index))
            return (old if mode == runner.MODES[0] else new).copy()
        replacement = runner.replace_round_order_inputs
        def replace(*args):
            x = replacement(*args)
            if corrupt_independent:
                x['other_0_diff'] = 1.
            return x
        if inventory_mismatch:
            (root/'data/processed/mens_singles_2006_2025.csv').write_text('different inventory')
        args = ['runner', '--output', str(output), '--approved-protocol-sha256', runner.sha256(protocol)]
        self.last_calls = calls
        with ExitStack() as stack:
            for name, value in [('ROOT', root), ('PROTOCOL', protocol),
                                ('__file__', str(root/'scripts/train_round_order_round13.py'))]:
                stack.enter_context(patch.object(runner, name, value))
            stack.enter_context(patch('sys.argv', args))
            stack.enter_context(patch.object(runner, 'load_inputs', return_value=inputs))
            stack.enter_context(patch.object(runner, 'load_tour_history', return_value=pd.DataFrame(index=range(44164))))
            stack.enter_context(patch.object(runner, 'build_round_order_features', side_effect=build))
            stack.enter_context(patch.object(runner, 'replace_round_order_inputs', side_effect=replace))
            stack.enter_context(patch.object(runner, 'fit_shared_control', side_effect=fit))
            stack.enter_context(patch.object(runner, 'accuracy_interval', return_value={'synthetic':True}))
            stack.enter_context(patch.object(runner, 'cluster_interval', return_value={'synthetic':True}))
            stack.enter_context(redirect_stdout(io.StringIO()))
            runner.main()
        return output, inputs, calls

    def test_eight_fake_fits_full_cohorts_freeze_lineage_and_saved_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            out, inputs, calls = self.run_mock(Path(directory))
            self.assertEqual([(y,m) for y,m,_ in calls], [(y,m) for y in (*runner.FOLDS,2023) for m in runner.MODES])
            registry = json.loads((out/'search_registry.json').read_text())
            self.assertEqual(registry['global_fits'], 8)
            self.assertEqual(registry['candidates'], list(runner.CANDIDATES))
            self.assertEqual(set(registry['replacements']), set(REPLACED_COLUMNS))
            self.assertEqual(len(registry['feature_names']), 326)
            self.assertTrue(registry['no_mixture_or_K_search'])
            for dependency in ['scripts/train_round5.py', 'scripts/metrics.py',
                               'scripts/multilevel_features.py', 'scripts/train_distillation_round7.py']:
                self.assertIn(dependency, registry['source_sha256'])
            meta = json.loads((out/'feature_metadata.json').read_text())
            self.assertEqual(meta['unchanged_columns'], 305)
            self.assertTrue(meta['unchanged_columns_exact'])
            self.assertEqual(meta['old_reconstruction_max_absolute_error'], 0)
            valid = pd.read_csv(out/'validation_predictions.csv')
            self.assertEqual(len(valid), 2588)
            self.assertEqual(len(pd.read_csv(out/'oof_predictions.csv')), 6130)
            freeze = json.loads((out/'pre2023_freeze.json').read_text())
            self.assertEqual(freeze['frozen_selection_sha256'], runner.sha256(out/'frozen_selection.json'))
            self.assertEqual(freeze['oof_predictions_sha256'], runner.sha256(out/'oof_predictions.csv'))
            bundle = joblib.load(out/'frozen_models.joblib')
            self.assertEqual(bundle['frozen_selection_sha256'], freeze['frozen_selection_sha256'])
            self.assertEqual(bundle['frozen']['recommendation'], runner.REFERENCE)
            self.assertFalse(bundle['registry']['final_test_evaluated'])
            self.assertEqual(len(bundle['training_match_ids']), 6132)
            # Reconstruct the second matrix using only the saved sparse replacement artifact.
            values = np.load(out/'feature_replacements.npz', allow_pickle=False)
            rows, original = inputs[:2]; reordered = original.copy()
            np.testing.assert_array_equal(values['match_id'], rows.match_id.to_numpy())
            reordered.loc[:, values['columns'].tolist()] = values['values']
            untouched = [c for c in original if c not in REPLACED_COLUMNS]
            np.testing.assert_array_equal(original[untouched], reordered[untouched])
            mask = rows.season.eq(2023)
            with patch.object(runner, 'fit_shared_control', side_effect=AssertionError('Inference must not fit')):
                p = runner.predict_round_order(bundle, original[mask], reordered[mask])
            np.testing.assert_allclose(p, valid[list(p)], rtol=0, atol=1e-16)
            self.assertEqual(len(pd.read_csv(out/'fit_populations.csv')), 8)
            self.assertEqual(len(pd.read_csv(out/'temporal_cv.csv')), 15)
            checks = json.loads((out/'control_reproduction.json').read_text())
            self.assertTrue(all(d['max_absolute_error']==0 and d['classification_changes']==0 for d in checks.values()))
            manifest = json.loads((out/'run_manifest.json').read_text())['artifact_sha256']
            for name in ['feature_replacements.npz', 'frozen_models.joblib', 'frozen_selection.json', 'validation_predictions.csv']:
                self.assertEqual(manifest[name], runner.sha256(out/name))
            # The actual two-file CLI path reloads the same parameters and emits
            # identities plus four forecasts, without calling a fit function.
            source_files = []
            for name, matrix in [('old', original), ('round', reordered)]:
                query = matrix.loc[mask].head(2).copy()
                query.insert(0, 'match_id', rows.loc[mask, 'match_id'].head(2).to_numpy())
                path = out/f'synthetic_query_{name}.csv'; query.to_csv(path, index=False)
                source_files.append(path)
            with patch('sys.argv', ['runner', '--output', str(out), '--predict-features', str(source_files[0]),
                       '--predict-round-features', str(source_files[1])]), \
                 patch.object(runner, 'fit_shared_control', side_effect=AssertionError('CLI must not fit')):
                runner.main()
            cli = pd.read_csv(out/'inference_predictions.csv')
            self.assertEqual(cli.match_id.tolist(), rows.loc[mask, 'match_id'].head(2).tolist())
            np.testing.assert_allclose(cli[list(p)], p.head(2), rtol=0, atol=1e-16)

    def test_old_control_mismatch_stops_before_new_branch_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, 'Old shared control failed reproduction'):
                self.run_mock(root, bad_control=True)
            self.assertEqual(len(self.last_calls), 1)
            self.assertFalse((root/'output/frozen_models.joblib').exists())

    def test_305_field_corruption_or_inventory_hash_mismatch_stops_before_fit(self):
        for kwargs in [dict(corrupt_independent=True), dict(inventory_mismatch=True)]:
            with tempfile.TemporaryDirectory() as directory, self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    self.run_mock(Path(directory), **kwargs)
                self.assertEqual(self.last_calls, [])

    def test_selection_tamper_stops_before_final_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, 'frozen decision changed'):
                self.run_mock(root, mutate_freeze=True)
            self.assertFalse((root/'output/validation_predictions.csv').exists())
            self.assertFalse((root/'output/frozen_models.joblib').exists())

    def test_source_change_prevents_completed_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, 'Code/protocol changed'):
                self.run_mock(root, mutate_source=True)
            self.assertFalse((root/'output/run_manifest.json').exists())

    def test_cli_requires_exact_protocol_empty_output_and_paired_inference_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); protocol = root/'protocol.md'; protocol.write_text('synthetic')
            output = root/'output'
            for extra in [[], ['--approved-protocol-sha256', 'bad']]:
                with patch.object(runner, 'PROTOCOL', protocol), patch('sys.argv', ['runner', '--output', str(output), *extra]), \
                     patch.object(runner, 'load_inputs') as load, redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    runner.main()
                load.assert_not_called(); self.assertFalse(output.exists())
            output.mkdir(); (output/'keep.txt').write_text('preserve')
            with patch.object(runner, 'PROTOCOL', protocol), patch('sys.argv', ['runner', '--output', str(output),
                 '--approved-protocol-sha256', runner.sha256(protocol)]), patch.object(runner, 'load_inputs') as load, \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.main()
            load.assert_not_called(); self.assertEqual((output/'keep.txt').read_text(), 'preserve')
            for flag in ['--predict-features', '--predict-round-features']:
                with patch('sys.argv', ['runner', flag, 'must-not-open.csv']), patch.object(runner.pd, 'read_csv') as read, \
                     redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    runner.main()
                read.assert_not_called()

    def test_cli_inference_rejects_mismatched_or_duplicate_match_ids(self):
        for ids in [['b', 'a'], ['a', 'a']]:
            old = pd.DataFrame({'match_id':['a', 'b'], 'elo_k32_diff':[40., 40.]})
            new = old.copy(); new['match_id'] = ids
            if ids[0] == ids[1]:
                old['match_id'] = ids
            with patch('sys.argv', ['runner', '--predict-features', 'old.csv', '--predict-round-features', 'new.csv']), \
                 patch.object(runner.pd, 'read_csv', side_effect=[old, new]), patch.object(runner.joblib, 'load') as load, \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.main()
            load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
