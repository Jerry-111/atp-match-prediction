"""One fixed surface-conditioned comparison; never read final-test outcomes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from scripts.recheck_market_baseline import ROOT, MARKET, digest
from scripts.train_market_residual_round8 import ResidualModel, mirror_input, raw_probability
from scripts.train_market_round5 import market_masks

BASE = 'history_linear_C0.03'
PROTOCOL = 'docs/research/explicit_surface_20261130.md'


def add_surface(x, surfaces, columns):
    """Keep original features; add two surface deviations with odd A/B parity."""
    if not x.index.equals(surfaces.index) or not surfaces.isin(['Hard', 'Clay', 'Grass']).all():
        raise ValueError('Aligned, known match surfaces required')
    if len(set(columns)) != len(columns) or not all(c.endswith('_diff') for c in columns):
        raise ValueError('Unique odd player differences required')
    values = {}
    for surface in ('Clay', 'Grass'):
        flag = surfaces.eq(surface).to_numpy(float)
        existing = x[f'surface_is_{surface.lower()}'].to_numpy()
        if not np.array_equal(flag, existing):
            raise ValueError('Surface label disagrees with archived context')
        for name in columns:
            values[f'explicit_{surface.lower()}_{name}'] = flag*x[name].to_numpy()
    if set(values) & set(x):
        raise ValueError('Surface inputs already exist')
    out = pd.concat([x, pd.DataFrame(values, index=x.index)], axis=1)
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError('Nonfinite model inputs')
    return out, list(values)


def measure(y, p):
    y, p = np.asarray(y), np.asarray(p)
    q = np.clip(p, 1e-15, 1-1e-15)
    return dict(matches=len(y), correct=int(((p >= .5) == y).sum()),
                accuracy=float(np.mean((p >= .5) == y)),
                log_loss=float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))),
                brier=float(np.mean((p-y)**2)))


def run(output):
    if output.exists():
        raise ValueError('Output must be a new directory')
    sources = [f'{MARKET}/{name}' for name in
               ('development_features.csv', 'frozen_models.joblib', 'oof_predictions.csv',
                'validation_predictions.csv')]
    sources += ['results/round3/development_targets.csv', 'results/round5/market/linked_matches.csv']
    manifest = json.loads((ROOT/'docs/archive/manifest.json').read_text())
    assert digest(ROOT/'docs/archive/files.csv') == manifest['files_csv_sha256']
    archive = pd.read_csv(ROOT/'docs/archive/files.csv').set_index('path')
    hashes = {p: digest(ROOT/p) for p in sources}
    assert all(hashes[p] == archive.loc[p, 'sha256'] for p in sources)
    targets = pd.read_csv(ROOT/sources[-2])
    assert targets.season.le(2023).all()
    rows = targets[targets.season.isin((2021, 2022, 2023))].reset_index(drop=True)
    x = pd.read_csv(ROOT/sources[0])
    assert len(rows) == len(x) and rows.match_id.is_unique
    saved = joblib.load(ROOT/sources[1])
    spec = saved['models'][BASE].spec.copy()
    assert len(spec['columns']) == 190 and spec['C'] == .03
    augmented, added = add_surface(x, rows.surface, spec['columns'])
    assert np.array_equal(augmented[x.columns].to_numpy(), x.to_numpy())
    mirrored, _ = add_surface(mirror_input(x), rows.surface, spec['columns'])
    assert np.array_equal(mirrored.to_numpy(), mirror_input(augmented).to_numpy())
    hard = rows.surface.eq('Hard')
    assert (augmented.loc[hard, added].to_numpy() == 0).all()
    new_spec = dict(spec, name='history_explicit_surface_C0.03', columns=spec['columns']+added)
    links = pd.read_csv(ROOT/sources[-1]).set_index('match_id').loc[rows.match_id]
    assert np.array_equal(links.season.to_numpy(), rows.season.to_numpy())
    utc = pd.Series(pd.to_datetime(links.market_match_utc, utc=True).to_numpy(), index=rows.index)
    original = pd.concat([pd.read_csv(ROOT/sources[2]), pd.read_csv(ROOT/sources[3])]).set_index('match_id')
    assert original.index.is_unique
    output.mkdir(parents=True)
    protocol_hash = digest(ROOT/PROTOCOL)
    runner_hash = digest(Path(__file__))
    registry = dict(protocol_sha256=protocol_hash, runner_sha256=runner_hash,
                    source_sha256=hashes, specs=[spec, new_spec], fitted_models=6,
                    decision_threshold=.5, alpha=1, final_test_evaluated=False,
                    exploratory=True, folds=['2021H2', '2022', '2023'])
    (output/'pre_fit_registry.json').write_text(json.dumps(registry, indent=2)+'\n')
    summaries, predictions, checks, populations = [], [], [], []
    for fold in ('2021H2', '2022', '2023'):
        if fold == '2023':
            va = rows.season.eq(2023)
            cutoff = pd.to_datetime(rows.loc[va, 'tourney_date']).min()-pd.Timedelta(days=21)
            tr = rows.season.le(2022) & pd.to_datetime(rows.tourney_date).le(cutoff)
        else:
            tr, va = market_masks(rows, fold)
            cutoff = pd.to_datetime(rows.loc[va, 'tourney_date']).min()-pd.Timedelta(days=21)
        tr = tr & x.quote_available.eq(1) & utc.le(cutoff.tz_localize('UTC'))
        vr, vx = rows[va], augmented[va]
        print(f'{fold}: fitting original and explicit surface; train={int(tr.sum())}, eval={int(va.sum())}', flush=True)
        models = {name: ResidualModel(s).fit(augmented[tr], rows[tr]) for name, s in
                  [('opening_history', spec), ('opening_history_surface', new_spec)]}
        p = {name: m.predict_proba(vx, alpha=1.) for name, m in models.items()}
        p['opening_market'] = raw_probability(vx)
        p['R4'] = vx.reference_probability.to_numpy()
        old = original.loc[vr.match_id]
        assert np.array_equal(old.a_won.to_numpy(), vr.a_won.to_numpy())
        control_error = float(np.max(np.abs(p['opening_history']-old[BASE+'_alpha1'].to_numpy())))
        assert control_error < 1e-10, f'Archived matched control changed: {control_error}'
        assert np.array_equal(p['opening_history'] >= .5, old[BASE+'_alpha1'].to_numpy() >= .5)
        assert np.max(np.abs(p['opening_market']-old.raw_market.to_numpy())) < 1e-14
        file = output/f'models_{fold}.joblib'
        joblib.dump(models, file)
        reload = joblib.load(file)
        for name, m in models.items():
            sym = float(np.max(np.abs(p[name]+m.predict_proba(mirror_input(vx))-1)))
            assert sym < 1e-12
            assert np.array_equal(p[name], reload[name].predict_proba(vx))
            absent = vx.quote_available.eq(0).to_numpy()
            assert np.array_equal(p[name][absent], p['R4'][absent])
            design = np.clip(vx[m.spec['columns']].to_numpy()/m.scale_, -8., 8.)
            manual = np.clip(expit(vx.quote_logit_diff.to_numpy()+design@m.beta_), 1e-8, 1-1e-8)
            manual = np.where(absent, vx.reference_probability, manual)
            assert np.max(np.abs(manual-p[name])) < 1e-14
            checks.append(dict(fold=fold, model=name, symmetry_max_error=sym,
                               reloaded_exact=True, fallback_rows=int(absent.sum()),
                               manual_prediction_max_error=float(np.max(np.abs(manual-p[name]))),
                               archived_control_max_error=control_error))
        for surface in ('All', 'Hard', 'Clay', 'Grass'):
            mask = np.ones(len(vr), dtype=bool) if surface == 'All' else vr.surface.eq(surface).to_numpy()
            y = vr.a_won.to_numpy()[mask]
            base_right = (p['opening_history'][mask] >= .5) == y
            for name, prob in p.items():
                right = (prob[mask] >= .5) == y
                summaries.append(dict(fold=fold, surface=surface, model=name, **measure(y, prob[mask]),
                                      corrected_vs_history=int((right & ~base_right).sum()),
                                      newly_wrong_vs_history=int((~right & base_right).sum())))
        pred = vr[['match_id', 'season', 'tourney_date', 'surface', 'a_won']].reset_index(drop=True)
        for name, prob in p.items():
            pred[name] = prob
        pred['fold'] = fold
        predictions.append(pred)
        populations.append(dict(fold=fold, train_rows=int(tr.sum()), evaluation_rows=int(va.sum()),
                                cutoff=str(cutoff), last_quote=str(utc[tr].max()),
                                training_surfaces=rows.loc[tr, 'surface'].value_counts().to_dict()))
        print(pd.DataFrame(summaries).query('fold == @fold and surface == "All"').to_string(index=False), flush=True)
    assert digest(ROOT/PROTOCOL) == protocol_hash and digest(Path(__file__)) == runner_hash
    assert all(digest(ROOT/p) == value for p, value in hashes.items())
    pd.DataFrame(summaries).to_csv(output/'comparison.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output/'predictions.csv', index=False)
    verification = dict(checks=checks, populations=populations, source_hashes_unchanged=True,
                        protocol_and_runner_unchanged=True, original_features_unchanged=True,
                        augmentation_commutes_with_player_swap=True, hard_interactions_zero=True,
                        final_test_evaluated=False)
    (output/'verification.json').write_text(json.dumps(verification, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'reviews/explicit_surface_20261130')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.output)


if __name__ == '__main__':
    main()
