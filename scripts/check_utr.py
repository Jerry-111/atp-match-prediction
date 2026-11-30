"""Prepare UTR data requests or run a fixed development-only odds comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.metrics import score_probabilities
from scripts.recheck_market_baseline import ROOT, digest
from scripts.utr_features import RATING_COLUMNS, UTRCorrection, historical_features, load_ratings

PROTOCOL = 'docs/research/utr_integration_20261130.md'
EXPECTED = {2021: 2388, 2022: 2528, 2023: 2588}


def inputs():
    names = ['results/round3/development_targets.csv',
             'results/round5/market/linked_matches.csv',
             'results/round4/oof_predictions.csv',
             'results/round4/validation_predictions.csv']
    archive = ROOT/'docs/archive'
    manifest = json.loads((archive/'manifest.json').read_text())
    if digest(archive/'files.csv') != manifest['files_csv_sha256']:
        raise ValueError('Archive inventory changed')
    entries = pd.read_csv(archive/'files.csv').set_index('path')
    hashes = {name: digest(ROOT/name) for name in names}
    if any(hashes[name] != entries.loc[name, 'sha256'] for name in names):
        raise ValueError('Archived input changed')
    targets = pd.read_csv(ROOT/names[0])
    if not targets.season.le(2023).all():
        raise ValueError('Final-test targets are forbidden')
    rows = targets.loc[targets.season.isin(EXPECTED)].reset_index(drop=True)
    if rows.groupby('season').size().to_dict() != EXPECTED or not rows.match_id.is_unique:
        raise ValueError('Development cohorts changed')
    old = pd.concat([pd.read_csv(ROOT/name) for name in names[2:]]).set_index('match_id')
    links = pd.read_csv(ROOT/names[1]).set_index('match_id')
    if not old.index.is_unique or not links.index.is_unique:
        raise ValueError('Duplicate archived match identity')
    old, links = old.loc[rows.match_id], links.loc[rows.match_id].reset_index()
    if (not np.array_equal(old.a_won.to_numpy(), rows.a_won.to_numpy())
            or not np.array_equal(old.season.to_numpy(), rows.season.to_numpy())
            or not np.array_equal(links.season.to_numpy(), rows.season.to_numpy())
            or not links.opening_available.isin([0, 1]).all()):
        raise ValueError('Archived identity/label alignment failed')
    base = old['add_age_spline_C0.01'].to_numpy().copy()
    market = links.opening_available.eq(1).to_numpy()
    odds = links.loc[market, ['opening_odds_a', 'opening_odds_b']].to_numpy(float)
    if not np.isfinite(odds).all() or not (odds > 1).all():
        raise ValueError('Invalid paired opening odds')
    implied = 1/odds
    base[market] = implied[:, 0]/implied.sum(axis=1)
    queries = rows[['match_id', 'season', 'player_a_id', 'player_b_id']].copy()
    # Conservative historical UTR condition, not purported opening capture time.
    cutoff = pd.to_datetime(rows.tourney_date, utc=True)-pd.Timedelta(days=21)
    queries['prediction_time_utc'] = cutoff.astype(str)
    return rows, queries, links, base, market, hashes


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def prepare(output, rows, queries, hashes):
    requests = []
    for side in ('a', 'b'):
        request = queries[['match_id', 'season', f'player_{side}_id', 'prediction_time_utc']].copy()
        request = request.rename(columns={f'player_{side}_id': 'player_id'})
        request['player_name'] = rows[f'player_{side}_name']
        request['side'] = side
        requests.append(request)
    pd.concat(requests, ignore_index=True).to_csv(output/'utr_requests.csv', index=False)
    pd.DataFrame(columns=RATING_COLUMNS).to_csv(output/'ratings_template.csv', index=False)
    write_json(output/'manifest_template.json', dict(
        schema_version=1, ratings_csv_sha256='', historical_as_published=False,
        identity_mapping_verified=False, permitted_use='',
        sources={'SOURCE_ID': {'url': '', 'availability_evidence': ''}}))
    write_json(output/'verification.json', dict(
        status='awaiting_historical_utr', integration_prepared=True,
        real_utr_rows_loaded=0, fit_calls=0, final_test_evaluated=False,
        cohorts=EXPECTED, player_cutoff_requests=2*len(rows),
        unique_players=len(set(rows.player_a_id)|set(rows.player_b_id)),
        archived_input_sha256=hashes,
        note='Requests are not rating observations. No UTR accuracy has been measured.'))
    (output/'README.md').write_text(
        '# Historical UTR integration readiness\n\n'
        'Status: **awaiting historical UTR data**. No UTR model was trained.\n\n'
        f'Prepared {2*len(rows):,} player/cutoff requests for all 7,504 development '
        'matches in 2021–2023. The request file contains identities and cutoffs, '
        'not match outcomes. Each cutoff is tournament start minus 21 days.\n\n'
        '`ratings_template.csv` defines the expected import columns. '
        '`manifest_template.json` intentionally has false/empty attestations; '
        'complete them from actual source evidence, not assumptions. '
        'Neither file contains real UTR observations.\n\n'
        'After acquiring a suitable export, run from the repository root:\n\n'
        '```sh\n.venv/bin/python -m scripts.check_utr --ratings /path/ratings.csv '
        '--manifest /path/manifest.json --output /tmp/utr-comparison\n```\n\n'
        'Output must be a new directory. The runner fits one UTR-difference '
        'coefficient against the fixed opening-odds baseline, with exact fallback '
        'when either rating or the quote is absent. It evaluates fixed 2022 and '
        '2023 cohorts. No 2024–2025 targets can be loaded by this runner.\n')


def evaluate(output, rows, features, links, base, market):
    summaries, predictions, models, checks = [], [], {}, []
    for year in (2022, 2023):
        valid = rows.season.eq(year).to_numpy()
        deadline = pd.to_datetime(rows.loc[valid, 'tourney_date'], utc=True).min()-pd.Timedelta(days=21)
        train = ((rows.season.lt(year))
                 & pd.to_datetime(rows.tourney_date, utc=True).le(deadline)
                 & pd.to_datetime(links.market_match_utc, utc=True).le(deadline)).to_numpy()
        model = UTRCorrection(l2=.01).fit(base[train], features.loc[train], market[train],
                                         rows.loc[train, 'a_won'].to_numpy())
        p = model.predict_proba(base[valid], features.loc[valid], market[valid])
        models[str(year)] = dict(model=model.to_dict(), training_deadline=str(deadline),
                                 train_match_ids=rows.loc[train & market & features.utr_available.eq(1),
                                                          'match_id'].tolist())
        reloaded = UTRCorrection.from_dict(model.to_dict())
        reload_error = float(np.max(np.abs(p-reloaded.predict_proba(
            base[valid], features.loc[valid], market[valid]))))
        mirror = features.loc[valid].copy()
        mirror['utr_diff'] *= -1
        symmetry_error = float(np.max(np.abs(p+model.predict_proba(1-base[valid], mirror, market[valid])-1)))
        available = features.loc[valid, 'utr_available'].eq(1).to_numpy() & market[valid]
        if (reload_error != 0 or symmetry_error > 1e-12
                or not np.array_equal(p[~available], base[valid][~available])):
            raise ValueError('Prediction replay, symmetry or fallback check failed')
        checks.append(dict(season=year, reload_error=reload_error, symmetry_error=symmetry_error,
                           covered_rows=int(available.sum()), fallback_rows=int((~available).sum())))
        frame = rows.loc[valid, ['match_id', 'season', 'a_won']].copy()
        frame['opening_market'] = base[valid]
        frame['opening_market_utr'] = p
        frame['utr_correction_available'] = available
        for scope, selected in [('all', np.ones(len(frame), bool)), ('matched_coverage', available)]:
            if not selected.any():
                continue
            subset = frame.loc[selected]
            for name in ('opening_market', 'opening_market_utr'):
                score = score_probabilities(zip(subset.match_id, subset.a_won), zip(subset.match_id, subset[name]))
                summaries.append(dict(season=year, scope=scope, model=name, **score))
        predictions.append(frame)
    pd.DataFrame(summaries).to_csv(output/'comparison.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output/'predictions.csv', index=False)
    write_json(output/'models.json', models)
    disk = json.loads((output/'models.json').read_text())
    for year, saved in disk.items():
        mask = rows.season.eq(int(year)).to_numpy()
        p = UTRCorrection.from_dict(saved['model']).predict_proba(base[mask], features.loc[mask], market[mask])
        expected = predictions[(2022, 2023).index(int(year))].opening_market_utr.to_numpy()
        if not np.array_equal(p, expected):
            raise ValueError('Disk model reload changed predictions')
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--ratings', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output must be a new directory')
    if args.prepare_only and (args.ratings or args.manifest):
        parser.error('Preparation does not consume a rating export')
    if not args.prepare_only and (not args.ratings or not args.manifest):
        parser.error('Supply --ratings and --manifest, or explicitly use --prepare-only')
    rows, queries, links, base, market, hashes = inputs()
    args.output.mkdir(parents=True)
    if args.prepare_only:
        prepare(args.output, rows, queries, hashes)
        print('Prepared requests and templates; historical UTR missing; fit_calls=0.')
        return
    status = dict(status='running', fit_calls=0, final_test_evaluated=False)
    try:
        ratings, manifest = load_ratings(args.ratings, args.manifest)
        features, selected, coverage = historical_features(queries, ratings)
        features.to_csv(args.output/'features.csv', index=False)
        selected.to_csv(args.output/'selected_ratings.csv', index=False)
        write_json(args.output/'coverage.json', coverage)
        registry = dict(protocol_sha256=digest(ROOT/PROTOCOL), runner_sha256=digest(Path(__file__)),
                        features_sha256=digest(ROOT/'scripts/utr_features.py'),
                        archived_input_sha256=hashes, ratings_sha256=digest(args.ratings),
                        manifest_sha256=digest(args.manifest), source_manifest=manifest,
                        l2=.01, utr_cutoff='tournament_start_minus_21_days_00:00_UTC',
                        max_rating_age_days=365, comparison='opening_market vs opening_market_utr',
                        selection='none; report both frozen methods', threshold=.5,
                        exploratory=True, final_test_evaluated=False)
        write_json(args.output/'pre_fit_registry.json', registry)
        checks = evaluate(args.output, rows, features, links, base, market)
        checksums = {**hashes, PROTOCOL: registry['protocol_sha256'],
                     'scripts/check_utr.py': registry['runner_sha256'],
                     'scripts/utr_features.py': registry['features_sha256']}
        if (any(digest(ROOT/path) != expected for path, expected in checksums.items())
                or digest(args.ratings) != registry['ratings_sha256']
                or digest(args.manifest) != registry['manifest_sha256']):
            raise ValueError('Sources or frozen implementation changed during the run')
        status.update(status='completed', fit_calls=2, checks=checks,
                      real_utr_rows_loaded=len(ratings), source_coverage=coverage,
                      exploratory=True, input_hashes_unchanged=True,
                      independently_certified_source_timestamps=False)
    except Exception as error:
        status.update(status='incomplete', error=str(error), fit_calls=None,
                      note='No completed comparison; inspect artifacts before interpreting any partial run.')
        write_json(args.output/'verification.json', status)
        raise
    write_json(args.output/'verification.json', status)
    (args.output/'README.md').write_text(
        '# UTR opening-odds comparison\n\n'
        'Completed exploratory 2022/2023 comparison; see `comparison.csv`, '
        '`predictions.csv`, `models.json`, `coverage.json` and `verification.json`. '
        'No model is automatically adopted. `all` keeps the original full cohorts; '
        '`matched_coverage` is a diagnostic subset. Missing UTR leaves the opening '
        'baseline unchanged; missing odds retain the archived R4 fallback. '
        'UTR uses the declared T-21 cutoff, not an asserted opening-capture time. '
        'Historical source availability is attested, not independently certified. '
        '2024–2025 remains sealed.\n')
    print(pd.read_csv(args.output/'comparison.csv').to_string(index=False))


if __name__ == '__main__':
    main()
