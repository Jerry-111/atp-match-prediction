"""Audit saved development forecasts; never train predictors or load holdouts.

The scalar GLMs below are explicitly retrospective diagnostic fits, not new
forecast models. Their coefficients must not be used to select a new predictor.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import binomtest, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = 'history_linear_C0.03_alpha1'
POOLED = 'price_cat_d3_alpha1'
R4 = 'add_age_spline_C0.01'
INPUTS = (
    'data/processed/mens_singles_2006_2025.csv',
    'reviews/market_baseline_20261130/predictions.csv',
    'results/round8/market_residual/opening/oof_predictions.csv',
    'results/round8/market_residual/opening/validation_predictions.csv',
    'results/round4/oof_predictions.csv',
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_predictions(frame, columns):
    if frame.empty or frame.match_id.duplicated().any():
        raise ValueError('Nonempty, unique match IDs required')
    if not frame.season.isin(range(2006, 2024)).all():
        raise ValueError('Only development seasons through 2023 are allowed')
    if not frame.a_won.isin((0, 1)).all():
        raise ValueError('Binary development labels required')
    p = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(p).all() or np.any((p <= 0) | (p >= 1)):
        raise ValueError('Finite interior probabilities required')


def align(left, right):
    """Require the same cohort and labels, never silently inner-join rows away."""
    if left.match_id.duplicated().any() or right.match_id.duplicated().any():
        raise ValueError('Duplicate match IDs')
    if set(left.match_id) != set(right.match_id):
        raise ValueError('Cohort mismatch')
    out = right.set_index('match_id').loc[left.match_id].reset_index()
    for name in ('season', 'a_won'):
        if not np.array_equal(left[name].to_numpy(), out[name].to_numpy()):
            raise ValueError(f'{name} mismatch')
    return out


def load_inventory(path):
    rows = []
    with Path(path).open(newline='') as handle:
        for row in csv.DictReader(handle):
            # Filter before inspecting a_won or parsing any held-out payload.
            if row['source'] != 'tour' or not 2006 <= int(row['season']) <= 2023:
                continue
            if not row['match_id'].startswith('tour:') or row['a_won'] not in ('0', '1'):
                raise ValueError('Invalid development inventory identity/label')
            rows.append(dict(match_id=row['match_id'][5:], season=int(row['season']),
                             a_won=int(row['a_won']), rank_a=float(row['rank_a']),
                             rank_b=float(row['rank_b'])))
    frame = pd.DataFrame(rows)
    if frame.empty or frame.match_id.duplicated().any():
        raise ValueError('Invalid inventory')
    if not np.isfinite(frame[['rank_a', 'rank_b']]).all().all() or (
            frame[['rank_a', 'rank_b']] <= 0).any().any():
        raise ValueError('Positive ranks required')
    return frame


def losses(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return -(y * np.log(p) + (1-y) * np.log1p(-p))


def score(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return dict(matches=len(y), correct=int(np.sum((p >= .5) == y)),
                accuracy=float(np.mean((p >= .5) == y)),
                log_loss=float(losses(y, p).mean()), auc=float(roc_auc_score(y, p)))


def flips(y, base, candidate):
    y = np.asarray(y)
    before, after = np.asarray(base) >= .5, np.asarray(candidate) >= .5
    fixed = int(np.sum((before != y) & (after == y)))
    broken = int(np.sum((before == y) & (after != y)))
    n = fixed + broken
    return dict(fixed=fixed, broken=broken, flipped=n, net_correct=fixed-broken,
                mcnemar_exact_p=float(binomtest(fixed, n).pvalue) if n else 1.,
                iid_null_sd_net=float(np.sqrt(n)))


def block_interval(values, blocks, *, draws=4000, seed=20261130):
    frame = pd.DataFrame({'value': values, 'block': blocks})
    groups = frame.groupby('block').value.agg(['sum', 'count'])
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(groups), (draws, len(groups)))
    estimates = groups['sum'].to_numpy()[index].sum(1) / groups['count'].to_numpy()[index].sum(1)
    return dict(mean=float(np.mean(values)), low=float(np.quantile(estimates, .025)),
                high=float(np.quantile(estimates, .975)), blocks=len(groups), draws=draws)


def diagnostic_glm(y, x, offset, blocks):
    """One unpenalized coefficient; observed-information IID and cluster SEs."""
    y, x, offset = np.asarray(y, float), np.asarray(x, float), np.asarray(offset, float)
    if y.shape != x.shape or x.shape != offset.shape or not np.any(x):
        raise ValueError('Aligned informative diagnostic design required')
    def gradient(b):
        return float(np.dot(x, expit(offset+b*x)-y))
    coefficient = brentq(gradient, -64., 64., xtol=1e-13)
    p = expit(offset+coefficient*x)
    info = float(np.sum(x*x*p*(1-p)))
    cluster_scores = pd.Series(x*(y-p)).groupby(np.asarray(blocks)).sum()
    m = len(cluster_scores)
    robust_variance = float(np.sum(cluster_scores.to_numpy()**2) / info**2 * m/(m-1))
    return dict(coefficient=float(coefficient), iid_se=float(info**-.5),
                event_cluster_se=float(np.sqrt(robust_variance)),
                score_residual=abs(gradient(coefficient)), matches=len(y), clusters=m)


def conditional_simulation(frame, columns, *, draws=20000, seed=20261130):
    """Reviewer-style conditional simulation, NOT a full-search-valid p-value."""
    frame = frame[frame.raw_market.ne(.5)].copy()
    p = frame.raw_market.to_numpy()
    favourite_p = np.maximum(p, 1-p)
    bins = np.digitize(favourite_p, [.55, .60, .70, .80], right=False)
    favourite_lost = ((p >= .5) != frame.a_won.to_numpy()).astype(int)
    rates = np.array([favourite_lost[bins == b].mean() for b in range(5)])
    switched = ((frame[columns].to_numpy() >= .5) != (p >= .5)[:, None]).astype(np.int16)
    observed = (2*favourite_lost-1) @ switched
    rng = np.random.default_rng(seed)
    maxima, target_values = [], []
    target_index = columns.index(CANDIDATE)
    for start in range(0, draws, 250):
        count = min(250, draws-start)
        outcomes = (rng.random((count, len(frame))) < rates[bins]).astype(np.int16)
        net = (2*outcomes-1) @ switched
        maxima.extend(net.max(1).tolist())
        target_values.extend(net[:, target_index].tolist())
    maxima, target_values = np.asarray(maxima), np.asarray(target_values)
    exceed = float(np.mean(maxima >= observed[target_index]))
    return dict(draws=draws, seed=seed, bin_upset_rates=rates.tolist(),
                observed_target_net=int(observed[target_index]),
                maximum_mean=float(maxima.mean()), maximum_sd=float(maxima.std()),
                maximum_q95=float(np.quantile(maxima, .95)),
                maximum_tail_fraction=exceed,
                monte_carlo_se=float(np.sqrt(exceed*(1-exceed)/draws)),
                target_null_mean=float(target_values.mean()), target_null_sd=float(target_values.std()),
                limit='Conditions on fitted predictions and outcome-estimated bin rates; ignores event/player dependence and earlier adaptive search.')


def run(root, output):
    if output.exists():
        raise FileExistsError('Output must be new; archived results are never overwritten')
    hashes = {name: sha256(root/name) for name in INPUTS}
    inventory = load_inventory(root/INPUTS[0])
    replay = pd.read_csv(root/INPUTS[1])
    oof, validation = [pd.read_csv(root/name) for name in INPUTS[2:4]]
    r4 = pd.read_csv(root/INPUTS[4])
    columns = [c for c in oof if c not in ('match_id', 'season', 'a_won', 'raw_market')]
    if len(columns) != 27:
        raise ValueError('Expected exactly 27 archived variants')
    for frame, names in [(replay, ['R4', 'opening_market', 'opening_history']),
                         (oof, ['raw_market']+columns), (validation, ['raw_market']+columns),
                         (r4, [R4])]:
        validate_predictions(frame, names)
    if replay.opening_available.dtype != bool:
        raise ValueError('Quote availability must be explicit booleans')
    all_market = pd.concat([oof, validation], ignore_index=True)
    validate_predictions(all_market, ['raw_market']+columns)
    expected_cohorts = {2021: 911, 2022: 2528, 2023: 2588}
    if all_market.groupby('season').size().to_dict() != expected_cohorts:
        raise ValueError('Changed market cohorts')
    matched = align(replay, all_market[all_market.season.isin([2022, 2023])])
    if not np.allclose(replay.opening_market, matched.raw_market, atol=1e-14, rtol=0) or not np.allclose(
            replay.opening_history, matched[CANDIDATE], atol=1e-14, rtol=0):
        raise ValueError('Saved replay and R8 probability disagreement')

    checks, ranking, comparisons, flip_rows, diagnostics, curves, variants, ties = [], [], [], [], [], [], [], []
    def check(name, actual, expected, tolerance=0.):
        checks.append(dict(check=name, actual=float(actual), expected=float(expected),
                           tolerance=tolerance, passed=bool(abs(actual-expected) <= tolerance)))

    reported_rank = [66.1,65.4,67.0,68.1,66.5,67.7,67.4,66.2,68.0,68.9,67.6,65.4,63.5,61.4,63.5,62.9,64.4,63.4]
    for (year, g), expected in zip(inventory.groupby('season'), reported_rank):
        usable = g.rank_a.ne(g.rank_b)
        correct = int(np.sum((g.loc[usable, 'rank_a'] < g.loc[usable, 'rank_b']) == g.loc[usable, 'a_won']))
        acc = correct/int(usable.sum())
        ranking.append(dict(season=int(year), matches=len(g), rank_ties=int((~usable).sum()), correct=correct, accuracy=acc))
        check(f'rank_{year}_percent', acc*100, expected, .05)
    rank_map = pd.DataFrame(ranking).set_index('season').accuracy
    for year, g in all_market.groupby('season'):
        y = g.a_won.to_numpy()
        for name in columns:
            f = flips(y, g.raw_market, g[name])
            variants.append(dict(season=int(year), model=name, **f,
                                 log_loss_delta=float((losses(y, g[name])-losses(y, g.raw_market)).mean())))
        f = flips(y, g.raw_market, g[CANDIDATE])
        flip_rows.append(dict(season=int(year), model=CANDIDATE, **f,
                              log_loss_delta=float((losses(y, g[CANDIDATE])-losses(y, g.raw_market)).mean())))
        check(f'net_{year}', f['net_correct'], {2021:-11, 2022:-39, 2023:32}[year])
        if year in (2022, 2023):
            check(f'fixed_{year}', f['fixed'], {2022:109,2023:125}[year])
            check(f'broken_{year}', f['broken'], {2022:148,2023:93}[year])
        for name in ('raw_market', CANDIDATE, POOLED):
            comparisons.append(dict(season=int(year), subset='all', model=name, **score(y, g[name]),
                accuracy_gain_vs_rank_pp=None if year==2021 else 100*(score(y,g[name])['accuracy']-rank_map[year]),
                log_loss_gap_vs_opening=float((losses(y,g[name])-losses(y,g.raw_market)).mean())))
    for year, g in r4[r4.season.isin([2020, 2021])].groupby('season'):
        s = score(g.a_won, g[R4])
        comparisons.append(dict(season=int(year), subset='all', model='R4', **s,
                                accuracy_gain_vs_rank_pp=100*(s['accuracy']-rank_map[year]),
                                log_loss_gap_vs_opening=None))

    intervals, expectation, simulations = [], [], {}
    for year, g in replay.groupby('season'):
        blocks = g.match_id.str.split(':').str[0].to_numpy()
        for model in ('R4', 'opening_history'):
            values = losses(g.a_won, g[model])-losses(g.a_won, g.opening_market)
            intervals.append(dict(season=int(year), model=model, **block_interval(values, blocks, seed=20261130+int(year))))
        r = score(g.a_won,g.R4)
        comparisons.append(dict(season=int(year), subset='all', model='R4', **r,
            accuracy_gain_vs_rank_pp=100*(r['accuracy']-rank_map[year]),
            log_loss_gap_vs_opening=float((losses(g.a_won,g.R4)-losses(g.a_won,g.opening_market)).mean())))
        covered = g[g.opening_available]
        y, p = covered.a_won.to_numpy(), covered.opening_market.to_numpy()
        blocks = covered.match_id.str.split(':').str[0].to_numpy()
        for name in ('R4', 'opening_market', 'opening_history'):
            comparisons.append(dict(season=int(year), subset='quoted', model=name, **score(y,covered[name]),
                accuracy_gain_vs_rank_pp=None,
                log_loss_gap_vs_opening=float((losses(y,covered[name])-losses(y,p)).mean())))
        # Acceptance AUC uses all rows, consistent with the review's rounded values.
        for name, expected in [('opening_market',{2022:.761,2023:.745}[year]),
                               ('opening_history',{2022:.748,2023:.740}[year])]:
            check(f'auc_{year}_{name}', roc_auc_score(g.a_won,g[name]), expected, .001)
        offset = logit(p)
        for name, x, off in [('market_slope',offset,np.zeros(len(y))),
                             ('candidate_increment',logit(covered.opening_history)-offset,offset),
                             ('R4_increment',logit(covered.R4)-offset,offset)]:
            fit = diagnostic_glm(y,x,off,blocks)
            diagnostics.append(dict(season=int(year), diagnostic=name, **fit))
            if name != 'market_slope':
                expected = {'candidate_increment':{2022:.136,2023:.238},'R4_increment':{2022:.067,2023:-.064}}[name][year]
                check(f'coefficient_{year}_{name}', fit['coefficient'], expected, .005)
        e = float(np.maximum(p,1-p).mean())
        expectation.append(dict(season=int(year), matches=len(y), market_implied_accuracy=e,
                                iid_sd_if_probabilities_true=float(np.sqrt(np.sum(p*(1-p)))/len(y))))
        check(f'implied_accuracy_{year}', e, {2022:.6760,2023:.6764}[year], .00005)
        delta = logit(covered.opening_history)-offset
        for strength in (0., .1, .2, .3, .5, 1.):
            curves.append(dict(season=int(year), strength=strength,
                               log_loss=float(losses(y,expit(offset+strength*delta)).mean())))
        is_tie = g.opening_available & g.opening_market.eq(.5)
        tie_rule = np.where(is_tie, g.R4, g.opening_market)
        ties.append(dict(season=int(year), quote_ties=int(is_tie.sum()),
                         original_correct=score(g.a_won,g.opening_market)['correct'],
                         r4_tie_fallback_correct=score(g.a_won,tie_rule)['correct'],
                         note='Sensitivity only; archived >=0.5 rule remains unchanged'))
        source = align(g, all_market[all_market.season.eq(year)])
        simulations[str(year)] = conditional_simulation(source.loc[g.opening_available.to_numpy()],columns,seed=20261130+int(year))

    covered = replay[replay.opening_available]
    x = logit(covered.opening_market.to_numpy())
    blocks = covered.match_id.str.split(':').str[0].to_numpy()
    pooled_fit = diagnostic_glm(covered.a_won,x,np.zeros(len(x)),blocks)
    diagnostics.append(dict(season='2022+2023',diagnostic='market_slope',**pooled_fit))
    check('pooled_market_slope',pooled_fit['coefficient'],1.081,.005)
    pooled_delta = logit(covered.opening_history.to_numpy())-x
    diagnostics.append(dict(season='2022+2023',diagnostic='candidate_increment',
                            **diagnostic_glm(covered.a_won,pooled_delta,x,blocks)))
    check('three_period_net',sum(r['net_correct'] for r in flip_rows),-18)
    v = pd.DataFrame(variants)
    wide = v[v.season.isin([2022,2023])].pivot(index='model',columns='season',values='net_correct')
    correlations = dict(pearson=float(pearsonr(wide[2022],wide[2023]).statistic),
                        spearman=float(spearmanr(wide[2022],wide[2023]).statistic))
    check('pooled_choice_2023_net',wide.loc[POOLED,2023],5)
    check('candidate_two_year_net',wide.loc[CANDIDATE].sum(),-7)
    if hashes != {name:sha256(root/name) for name in INPUTS}:
        raise ValueError('Archived inputs changed during audit')
    output.mkdir(parents=True)
    tables = dict(ranking_by_year=ranking, comparison=comparisons, flips=flip_rows,
                  diagnostic_coefficients=diagnostics, shrinkage_diagnostic=curves,
                  all_variant_diagnostics=variants, tie_sensitivity=ties,
                  paired_loss_intervals=intervals, market_expectation=expectation,
                  claim_checks=checks)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(output/f'{name}.csv',index=False)
    verification = dict(status='passed' if all(c['passed'] for c in checks) else 'differences_found',
        checks=len(checks), failed_checks=[c for c in checks if not c['passed']],
        input_sha256=hashes, runner_sha256=sha256(Path(__file__)),
        predictive_model_fit_calls=0, retrospective_diagnostic_fit_calls=len(diagnostics),
        final_test_evaluated=False, development_max_year=2023, archive_probabilities_unchanged=True,
        decision_threshold=.5, bootstrap_unit='year-specific tournament ID', bootstrap_draws=4000,
        variant_correlations=correlations, conditional_simulations=simulations,
        limits=['No source identity/quote-time re-adjudication, feature rebuilding, optimizer replay or final test.',
                'Diagnostic regressions fit already-observed outcomes; coefficients/curves are not new validated predictors.',
                'IID and event-cluster SEs do not account for all cross-event player dependence or adaptive search.',
                'Conditional simulation is descriptive, not a full-procedure multiplicity correction.',
                'Only numerical acceptance claims are checked; causal/generalization claims require separate appraisal.'])
    verification['output_sha256'] = {p.name:sha256(p) for p in sorted(output.glob('*.csv'))}
    (output/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    return verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    result = run(ROOT,args.output)
    print(json.dumps({k:result[k] for k in ('status','checks','failed_checks','predictive_model_fit_calls',
                                           'retrospective_diagnostic_fit_calls','final_test_evaluated')},indent=2))


if __name__ == '__main__':
    main()
