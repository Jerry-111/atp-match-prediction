"""Four historical set-result order controls with pre-2023 selection."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.set_order_features_round15 import (
    CONTROL_ODD, REAL_ODD, PSEUDO_ODD, FEATURE_NAMES, build_set_order_features,
)
from scripts.metrics import score_probabilities
from scripts.residual_state_round12 import fit_shared_control
from scripts.train_models import ROOT, FOLDS, sha256, temporal_masks, mean_loss, cluster_interval
from scripts.train_round5 import REFERENCE, accuracy_interval
from scripts.train_residual_state_round12 import BASE, load_inputs, check_control, correct, dump_json

MODES = ('original', 'unordered', 'real_order', 'pseudo_order')
# The damaged-order negative control is reported, never selected for deployment.
CANDIDATES = (*MODES[:3], REFERENCE)
PROTOCOL = ROOT / 'docs/research/round15_set_order_protocol.md'
SOURCE_DIR = ROOT / 'results/round15'
PAIRS = (('unordered', 'original'), ('real_order', 'unordered'),
         ('pseudo_order', 'unordered'), ('real_order', 'pseudo_order'),
         ('real_order', 'original'))
WIDTHS = dict(zip(MODES, (256, 274, 276, 276)))
REQUIRED_BINDINGS = (
    'docs/research/round15_set_order_protocol.md',
    'docs/research/round15_decisions.md',
    'docs/research/round15_set_order_evidence.md',
    'scripts/train_set_order_round15.py', 'scripts/set_order_features_round15.py',
    'scripts/set_order_source_round15.py', 'scripts/audit_set_order_features_round15.py',
    'scripts/audit_set_order_models_round15.py',
    'scripts/round2_learning.py', 'scripts/residual_state_round12.py',
    'scripts/train_residual_state_round12.py', 'scripts/train_models.py',
    'scripts/train_round5.py', 'scripts/train_distillation_round7.py', 'scripts/metrics.py',
    'scripts/advanced_features.py', 'scripts/baseline.py', 'scripts/multilevel_features.py',
    'scripts/model_event_metadata.py', 'scripts/paper_margin_features.py', 'scripts/serve_features.py',
    'data-manifest.json', 'history-manifest.json', 'requirements-modeling.txt',
    'results/round15/source_manifest.json', 'results/round15/source_qualification.json',
    'results/round15/feature_artifact_audit.json',
)


def expanded_specs(base_spec):
    specs = {}
    for mode in MODES:
        spec = deepcopy(base_spec)
        spec['name'] = mode
        added = [] if mode == 'original' else list(CONTROL_ODD)
        if mode == 'real_order':
            added += list(REAL_ODD)
        elif mode == 'pseudo_order':
            added += list(PSEUDO_ODD)
        spec['columns'] += added
        spec['odd_columns'] += added
        if (len(spec['columns']) != len(set(spec['columns']))
                or not all(n.endswith('_diff') for n in added)):
            raise ValueError('Unique antisymmetric added inputs required')
        specs[mode] = spec
    return specs


def select_single(y, predictions, mask):
    y, mask = np.asarray(y), np.asarray(mask, dtype=bool)
    if (y.ndim != 1 or mask.shape != y.shape or not mask.any()
            or not np.isin(y, [0, 1]).all() or set(predictions) != set(CANDIDATES)):
        raise ValueError('Exact four candidates and aligned binary selection rows required')
    values = {name: np.asarray(p) for name, p in predictions.items()}
    if any(p.shape != y.shape or not np.isfinite(p).all()
           or np.any((p < 0) | (p > 1)) for p in values.values()):
        raise ValueError('Invalid selection probabilities')
    losses = {n: mean_loss(y[mask], p[mask]) for n, p in values.items()}
    counts = {n: correct(y[mask], p[mask]) for n, p in values.items()}
    limit = losses[REFERENCE] + .005
    eligible = sorted(n for n in values if losses[n] <= limit)
    chosen = min(eligible, key=lambda n: (-counts[n], losses[n], n))
    return dict(choice=chosen, correct=counts[chosen], selection_rows=int(mask.sum()),
                mean_log_loss=losses[chosen], loss_limit=limit,
                eligible_models=eligible, mixture_search=False)


def choose_procedure(y, predictions, seasons):
    y, seasons = np.asarray(y), np.asarray(seasons)
    if seasons.shape != y.shape or set(np.unique(seasons)) != set(FOLDS):
        raise ValueError('Exactly 2020--2022 OOF rows required')
    if any(int(np.count_nonzero(seasons == year)) != count for year, count in
           {2020: 1214, 2021: 2388, 2022: 2528}.items()):
        raise ValueError('Unchanged complete forward cohorts required')
    early = select_single(y, predictions, np.isin(seasons, [2020, 2021]))
    held = seasons == 2022
    reference = np.asarray(predictions[REFERENCE])[held]
    candidate = np.asarray(predictions[early['choice']])[held]
    gain = correct(y[held], candidate) - correct(y[held], reference)
    before, after = mean_loss(y[held], reference), mean_loss(y[held], candidate)
    passed = gain >= 13 and after <= before + .005
    return dict(procedure='adopt_accuracy_model' if passed else 'retain_round4',
                early_selection=early, gate_season=2022, gate_rows=2528,
                reference_correct=correct(y[held], reference),
                candidate_correct=correct(y[held], candidate), net_correct=gain,
                required_net_correct=13, reference_log_loss=before,
                candidate_log_loss=after, allowed_loss_increase=.005)


def verify_readiness(directory=SOURCE_DIR, root=ROOT):
    """Require reviewed code and audited inputs before any empirical fitting."""
    readiness = json.loads((directory / 'pre_fit_readiness.json').read_text())
    if (readiness.get('empirical_fit_started') is not False
            or readiness.get('source_admission') is not True
            or readiness.get('final_test_evaluated') is not False
            or set(readiness.get('readiness', {})) != {'features', 'research', 'audit'}
            or not all(value.get('ready') is True for value in readiness['readiness'].values())):
        raise ValueError('Explicit source and three-role readiness required')
    if not set(REQUIRED_BINDINGS).issubset(readiness.get('source_sha256', {})):
        raise ValueError('Critical code, protocol and source hash bindings required')
    for path, digest in readiness['source_sha256'].items():
        if sha256(root / path) != digest:
            raise ValueError('Reviewed source changed: ' + path)
    required_inputs = {str((directory / 'source_records.csv.gz').relative_to(root))}
    if not required_inputs.issubset(readiness.get('input_sha256', {})):
        raise ValueError('Complete qualified source artifact binding required')
    for path, digest in readiness['input_sha256'].items():
        if sha256(root / path) != digest:
            raise ValueError('Reviewed input changed: ' + path)
    audit = json.loads((directory / 'feature_artifact_audit.json').read_text())
    if (audit.get('status') != 'passed' or audit.get('target_rows') != 36421
            or audit.get('final_test_evaluated') is not False
            or audit.get('final_2024_2025_raw_opened') is not False):
        raise ValueError('Full independent source/feature audit and final seal required')
    return readiness


def predict_set_order(bundle, original, extra):
    if original.empty or not original.index.equals(extra.index):
        raise ValueError('Aligned nonempty original/new matrices required')
    if original.columns.duplicated().any() or extra.columns.duplicated().any():
        raise ValueError('Duplicate feature columns')
    old_names = bundle['old_feature_names']
    if not set(old_names).issubset(original) or not set(FEATURE_NAMES).issubset(extra):
        raise ValueError('All old and new feature columns required')
    old = original.loc[:, old_names].astype(float)
    new = extra.loc[:, FEATURE_NAMES].astype(float)
    if not np.isfinite(old.to_numpy()).all() or not np.isfinite(new.to_numpy()).all():
        raise ValueError('Finite features required')
    full = pd.concat([old, new], axis=1)
    values = {name: model.predict_proba(full) for name, model in bundle['models'].items()}
    if set(values) != set(MODES) or any(
        np.asarray(p).shape != (len(full),) or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1)) for p in values.values()
    ):
        raise ValueError('Invalid saved model prediction')
    return pd.DataFrame(values, index=original.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=SOURCE_DIR / 'models')
    parser.add_argument('--approved-protocol-sha256')
    parser.add_argument('--predict-features', type=Path)
    parser.add_argument('--predict-order-features', type=Path)
    args = parser.parse_args()
    out = args.output
    if bool(args.predict_features) != bool(args.predict_order_features):
        parser.error('Both original and set-order feature CSVs required')
    if args.predict_features:
        old, new = pd.read_csv(args.predict_features), pd.read_csv(args.predict_order_features)
        if ('match_id' not in old or 'match_id' not in new or old.match_id.duplicated().any()
                or not old.match_id.equals(new.match_id)):
            parser.error('Identical unique ordered match IDs required')
        result = predict_set_order(joblib.load(out / 'frozen_models.joblib'), old, new)
        result.insert(0, 'match_id', old.match_id.to_numpy())
        result.to_csv(out / 'inference_predictions.csv', index=False)
        return
    if not args.approved_protocol_sha256 or sha256(PROTOCOL) != args.approved_protocol_sha256:
        parser.error('Exact reviewed protocol hash required before fitting')
    if out.exists() and any(out.iterdir()):
        parser.error('Use an empty new output directory; preserve frozen runs')
    readiness = verify_readiness()
    rows, base, base_spec, old_oof, old_valid, prior_hashes, target_sha = load_inputs()
    records = pd.read_csv(SOURCE_DIR / 'source_records.csv.gz',
                          dtype={'player_id': str, 'opponent_id': str})
    extra = build_set_order_features(rows.drop(columns='a_won'), history=records)
    if not extra.index.equals(base.index) or list(extra.columns) != list(FEATURE_NAMES):
        raise ValueError('Set-order feature schema or target alignment changed before fitting')
    full = pd.concat([base, extra], axis=1)
    if not np.array_equal(base.to_numpy(), full.loc[:, base.columns].to_numpy()):
        raise ValueError('Old 326 inputs changed')
    specs = expanded_specs(base_spec)
    out.mkdir(parents=True, exist_ok=True)
    registry = dict(round=15, modes=list(MODES), candidates=list(CANDIDATES),
        report_only_negative_control='pseudo_order',
        specs=specs, old_feature_names=list(base), new_feature_names=list(extra),
        source_sha256=readiness['source_sha256'],
        source_readiness_sha256=sha256(SOURCE_DIR / 'pre_fit_readiness.json'),
        source_manifest_sha256=sha256(SOURCE_DIR / 'source_manifest.json'),
        source_qualification_sha256=sha256(SOURCE_DIR / 'source_qualification.json'),
        source_feature_audit_sha256=sha256(SOURCE_DIR / 'feature_artifact_audit.json'),
        input_sha256=readiness['input_sha256'],
        target_sha256=target_sha, previous_artifact_sha256=prior_hashes,
        protocol_sha256=sha256(PROTOCOL), folds=list(FOLDS), global_fits=16,
        decision_threshold=.5, final_test_evaluated=False, exploratory_after_2023=True,
        new_information='historical_set_result_order', pseudo_used_for_selection=False, feature_metadata=extra.attrs)
    dump_json(out / 'search_registry.json', registry)
    np.savez_compressed(out / 'set_order_features.npz', match_id=rows.match_id.to_numpy(dtype=str),
                        columns=np.asarray(extra.columns, dtype=str), values=extra.to_numpy())
    predictions, checks, populations = [], {}, []
    frozen = frozen_sha = None
    for year in (*FOLDS, 2023):
        if year == 2023:
            oof = pd.concat(predictions, ignore_index=True)
            oof.to_csv(out / 'oof_predictions.csv', index=False)
            values = {n: oof[n].to_numpy() for n in CANDIDATES}
            gate = choose_procedure(oof.a_won, values, oof.season)
            pooled = select_single(oof.a_won, values, np.ones(len(oof), dtype=bool))
            frozen = dict(procedure_gate=gate, pooled_selection=pooled,
                recommendation=pooled['choice'] if gate['procedure'] == 'adopt_accuracy_model' else REFERENCE,
                decision_threshold=.5, selection_before_2023=True, final_test_evaluated=False)
            dump_json(out / 'frozen_selection.json', frozen)
            frozen_sha = sha256(out / 'frozen_selection.json')
            dump_json(out / 'pre2023_freeze.json', dict(recorded_at_utc=datetime.now(timezone.utc).isoformat(),
                frozen_selection_sha256=frozen_sha, oof_sha256=sha256(out / 'oof_predictions.csv')))
        train, valid = temporal_masks(rows, year)
        query = rows.loc[valid].reset_index(drop=True)
        previous = old_valid if year == 2023 else old_oof.loc[old_oof.season.eq(year)]
        if query.match_id.tolist() != previous.match_id.tolist():
            raise ValueError('Prior cohort alignment changed')
        models = {}
        for mode in MODES:
            model = fit_shared_control(specs[mode], full.loc[train], rows.loc[train])
            if model.design_width_ != WIDTHS[mode]:
                raise ValueError('Fixed design width changed')
            models[mode] = model
            if mode == MODES[0]:
                checks[str(year)] = check_control(query.a_won, model.predict_proba(full.loc[valid]), previous[BASE])
            populations.append(dict(year=year, model=mode, training_rows=int(train.sum()),
                target_rows=int(valid.sum()), design_width=int(model.design_width_),
                latest_training_date=str(pd.to_datetime(rows.tourney_date[train]).max()),
                earliest_query_cutoff=str(pd.to_datetime(query.tourney_date).min() - pd.Timedelta(days=21)),
                optimizer_iterations=int(model.estimator_.n_iter_[0])))
        if year == 2023 and sha256(out / 'frozen_selection.json') != frozen_sha:
            raise ValueError('Pre-2023 decision changed')
        bundle = dict(year=year, models=models, old_feature_names=list(base),
            new_feature_names=list(extra), specs=specs, frozen=frozen,
            frozen_selection_sha256=frozen_sha, registry=registry,
            training_match_ids=rows.match_id[train].tolist())
        p = predict_set_order(bundle, base.loc[valid], extra.loc[valid])
        joblib.dump(bundle, out / f'model_{year}.joblib')
        replay = predict_set_order(joblib.load(out / f'model_{year}.joblib'), base.loc[valid], extra.loc[valid])
        if not np.array_equal(p.to_numpy(), replay.to_numpy()):
            raise ValueError('Saved model reload changed probabilities')
        for name in MODES:
            print(f'{year} {name}: {correct(query.a_won, p[name])}/{len(query)}, loss={mean_loss(query.a_won.to_numpy(), p[name].to_numpy()):.6f}', flush=True)
        p[REFERENCE] = previous[REFERENCE].to_numpy()
        frame = pd.concat([query, p.reset_index(drop=True)], axis=1)
        if year < 2023:
            predictions.append(frame)
        else:
            joblib.dump(bundle, out / 'frozen_models.joblib')
            frame['rank_reference'] = old_valid.rank_reference.to_numpy()
            frame['previous_round5_exploration'] = old_valid.accuracy_grid_blend.to_numpy()
            frame.to_csv(out / 'validation_predictions.csv', index=False)
    dump_json(out / 'control_reproduction.json', checks)
    pd.DataFrame(populations).to_csv(out / 'fit_populations.csv', index=False)
    table = []
    for name in (*MODES, REFERENCE, 'rank_reference', 'previous_round5_exploration'):
        scores = score_probabilities(zip(frame.match_id, frame.a_won), zip(frame.match_id, frame[name]))
        table.append(dict(model=name, recommended=name == frozen['recommendation'], **scores,
                          brier=float(np.mean((frame.a_won - frame[name]) ** 2))))
    table = pd.DataFrame(table)
    table.to_csv(out / 'validation_comparison.csv', index=False)
    cv, matched, intervals = [], [], {}
    for year in FOLDS:
        part = oof.loc[oof.season.eq(year)]
        for name in (*MODES, REFERENCE):
            cv.append(dict(year=year, model=name, rows=len(part), correct=correct(part.a_won, part[name]),
                accuracy=correct(part.a_won, part[name]) / len(part),
                mean_log_loss=mean_loss(part.a_won.to_numpy(), part[name].to_numpy())))
    pd.DataFrame(cv).to_csv(out / 'temporal_cv.csv', index=False)
    for new, old in PAIRS:
        for year, part in [(y, oof.loc[oof.season.eq(y)]) for y in FOLDS] + [(2023, frame)]:
            matched.append(dict(year=year, candidate=new, control=old, rows=len(part),
                candidate_correct=correct(part.a_won, part[new]), control_correct=correct(part.a_won, part[old]),
                net_correct=correct(part.a_won, part[new]) - correct(part.a_won, part[old]),
                loss_change=mean_loss(part.a_won.to_numpy(), part[new].to_numpy()) - mean_loss(part.a_won.to_numpy(), part[old].to_numpy()),
                classifications_changed=int(np.count_nonzero((part[new].to_numpy() >= .5) != (part[old].to_numpy() >= .5)))))
        intervals[new + '_vs_' + old] = dict(
            accuracy=accuracy_interval(frame, frame[old].to_numpy(), frame[new].to_numpy()),
            log_loss=cluster_interval(frame, frame[old].to_numpy(), frame[new].to_numpy()))
    pd.DataFrame(matched).to_csv(out / 'matched_controls.csv', index=False)
    dump_json(out / 'summary.json', dict(round=15, rows=2588, oof_rows=6130,
        target_correct=1812, recommendation=frozen['recommendation'],
        frozen_selection_sha256=frozen_sha, matched_intervals=intervals,
        global_fits=16, control_reproduction=checks, final_test_evaluated=False,
        exploratory_after_2023=True, new_information='historical_set_result_order', pseudo_used_for_selection=False))
    for path, digest in registry['source_sha256'].items():
        if sha256(ROOT / path) != digest:
            raise ValueError('Code/source/protocol changed during fitting: ' + path)
    for path, digest in registry['input_sha256'].items():
        if sha256(ROOT / path) != digest:
            raise ValueError('Source input changed during fitting: ' + path)
    if sha256(SOURCE_DIR / 'pre_fit_readiness.json') != registry['source_readiness_sha256']:
        raise ValueError('Pre-fit readiness changed during fitting')
    dump_json(out / 'run_manifest.json', dict(completed_at_utc=datetime.now(timezone.utc).isoformat(),
        artifact_sha256={p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()}))
    print(table.to_string(index=False), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
