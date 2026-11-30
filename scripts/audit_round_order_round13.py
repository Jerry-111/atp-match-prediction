"""Independent partial-order and feature-lineage oracle for Round 13.

All reconstruction uses the same already-eligible history. This is a comparison
of update conventions, not evidence that tournament dates are actual match
times or that the original batched ratings are erroneous.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import groupby
import hashlib
import json
from math import log, log1p
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from scripts.audit_residual_state_round12 import (
    independent_metrics, independent_design, audit_transform, independent_outer_indices,
    independent_fingerprint, independent_interval, _transform_hash,
)

ROUND_ORDER = {'R128': 0, 'R64': 1, 'R32': 2, 'R16': 3, 'QF': 4, 'SF': 5, 'F': 6}
K_VALUES = (16, 32, 64)
WINDOWS = (90, 364, 728)
RATING_FIELDS = tuple(f'{prefix}elo_k{k}_diff' for k in K_VALUES
                      for prefix in ('', 'surface_', 'shrunk_surface_', 'blend_'))
CORE_FIELDS = (*RATING_FIELDS, 'elo_k32_mean', 'elo_k32_trend90_diff',
               *(f'{scope}_{window}_residual_diff' for window in WINDOWS
                 for scope in ('form', 'surface_form')))
REPLACED_FIELDS = (*CORE_FIELDS, 'format_elo_diff')
MODES = ('old_date_batch', 'safe_event_round_batch')
REFERENCE = 'previous_probability_recommendation'
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Match:
    day: date
    identifier: str
    event: str
    a: str
    b: str
    won: int
    surface: str
    round: str


def _day(value):
    text = str(value)
    if len(text) == 8 and text.isdigit():
        return date(int(text[:4]), int(text[4:6]), int(text[6:]))
    return date.fromisoformat(text[:10])


def independent_history(inventory, latest):
    """Validate metadata first; never inspect labels after the last needed date."""
    latest = _day(latest)
    selected = inventory.loc[inventory.source.eq('tour') &
                             pd.to_numeric(inventory.season).between(2006, 2023)]
    metadata, editions, seen = [], {}, set()
    columns = ['match_id', 'season', 'tourney_id', 'tourney_date', 'player_a_id',
               'player_b_id', 'surface', 'round']
    for index, row in zip(selected.index, selected[columns].itertuples(index=False, name=None)):
        identifier, season, event, raw_day, a, b, surface, stage = row
        day, season = _day(raw_day), int(season)
        if not (day.year == season or (day.year == season - 1 and day.month == 12 and day.day >= 25)):
            raise ValueError('Historical season/date mismatch')
        if identifier in seen or not str(identifier).strip():
            raise ValueError('Unique match identity required')
        seen.add(identifier)
        if (pd.isna(a) or pd.isna(b) or str(a) == str(b)
                or surface not in ('Hard', 'Clay', 'Grass')):
            raise ValueError('Invalid players or surface')
        key = (season, str(event))
        signature = (day, surface)
        if key in editions and editions[key] != signature:
            raise ValueError('One edition must have one nominal date and surface')
        editions[key] = signature
        if day <= latest:
            metadata.append((index, day, str(identifier), str(event), str(a), str(b), surface, str(stage)))
    output = []
    for index, day, identifier, event, a, b, surface, stage in metadata:
        won = selected.at[index, 'a_won']
        if won not in (0, 1, '0', '1'):
            raise ValueError('Eligible outcome must be binary')
        output.append(Match(day, identifier, event, a, b, int(won), surface, stage))
    return sorted(output, key=lambda row: (row.day, row.identifier))


def independent_eligibility(matches):
    """Return edition decisions and day-wide conflict decisions without dropping rows."""
    editions, day_players = defaultdict(list), defaultdict(lambda: defaultdict(set))
    for row in matches:
        editions[row.event].append(row)
        day_players[row.day][row.a].add(row.event)
        day_players[row.day][row.b].add(row.event)
    unsafe_days = {day for day, players in day_players.items() if any(len(v) > 1 for v in players.values())}
    decisions = {}
    for event, rows in editions.items():
        reasons = set()
        if len({(r.day, r.surface) for r in rows}) != 1:
            raise ValueError('An edition crosses nominal dates or surfaces')
        if any(r.round == 'RR' for r in rows): reasons.add('round_robin')
        if any(r.round not in ROUND_ORDER and r.round != 'RR' for r in rows): reasons.add('unknown_round')
        appearances = defaultdict(list)
        for row in rows:
            appearances[row.a].append((row.round, row.won, row.identifier))
            appearances[row.b].append((row.round, 1 - row.won, row.identifier))
        for path in appearances.values():
            stages = [r[0] for r in path]
            if len(stages) != len(set(stages)): reasons.add('duplicate_player_round')
            known = [(ROUND_ORDER[stage], won) for stage, won, _ in path if stage in ROUND_ORDER]
            for stage, won in known:
                if not won and any(later > stage for later, _ in known): reasons.add('played_after_loss')
        if rows[0].day in unsafe_days: reasons.add('shared_player_across_events')
        decisions[event] = dict(eligible=not reasons, reasons=sorted(reasons), matches=len(rows), day=rows[0].day)
    return decisions, unsafe_days


def expectation(difference):
    # Match the registered base-10 scale, not a refitted logistic scale.
    return 1. / (1. + 10. ** (-difference / 400.))


class IndependentRatings:
    """Plain dictionary implementation, independent of the production rating helpers."""

    def __init__(self, matches, mode):
        if mode not in ('date', 'round'):
            raise ValueError('Unknown replay mode')
        matches = sorted(matches, key=lambda row: (row.day, row.identifier))
        self.decisions, self.unsafe_days = independent_eligibility(matches)
        self.rating = defaultdict(lambda: 1500.)
        self.snapshots = defaultdict(list)
        self.observed = defaultdict(list)
        self.pairs = defaultdict(list)
        self.replayed_match_ids = set()
        for day, grouped in groupby(matches, key=lambda row: row.day):
            daily = list(grouped)
            if mode == 'date' or day in self.unsafe_days:
                batches = [daily]
            else:
                events = defaultdict(list)
                for row in daily: events[row.event].append(row)
                batches = []
                for event in sorted(events):
                    if not self.decisions[event]['eligible']:
                        batches.append(events[event])
                    else:
                        stages = defaultdict(list)
                        for row in events[event]: stages[ROUND_ORDER[row.round]].append(row)
                        batches.extend(stages[stage] for stage in sorted(stages))
                        self.replayed_match_ids.update(row.identifier for row in events[event])
            changed = set()
            for batch in batches:
                deltas = defaultdict(float)
                for row in sorted(batch, key=lambda r: r.identifier):
                    residual = row.won - expectation(self.rating['overall', 32, row.a] - self.rating['overall', 32, row.b])
                    for player, won, effect in [(row.a, row.won, residual), (row.b, 1 - row.won, -residual)]:
                        self.observed['overall', player].append((day, won, effect))
                        self.observed['surface', player, row.surface].append((day, won, effect))
                    low, high = sorted((row.a, row.b))
                    self.pairs[low, high].append((day, row.won if row.a == low else 1 - row.won, 0.))
                    for k in K_VALUES:
                        for scope in ('overall', 'surface'):
                            suffix = () if scope == 'overall' else (row.surface,)
                            ka, kb = (scope, k, row.a, *suffix), (scope, k, row.b, *suffix)
                            delta = k * (row.won - expectation(self.rating[ka] - self.rating[kb]))
                            deltas[ka] += delta; deltas[kb] -= delta
                for key, value in deltas.items():
                    self.rating[key] += value
                    changed.add(key)
            for key in changed:
                self.snapshots[key].append((day, self.rating[key]))
        self.histories = {}
        for key, observations in self.observed.items():
            self.histories[key] = self._cumulative(observations)
        for key, observations in self.pairs.items():
            self.histories['pair', *key] = self._cumulative(observations)

    @staticmethod
    def _cumulative(observations):
        ordered = sorted(observations, key=lambda row: row[0])
        return ([row[0] for row in ordered], np.r_[0., np.cumsum([row[1] for row in ordered])],
                np.r_[0., np.cumsum([row[2] for row in ordered])])

    def rating_at(self, key, cutoff):
        rows = self.snapshots.get(key, ())
        index = bisect_right(rows, (cutoff, float('inf'))) - 1
        return 1500. if index < 0 else rows[index][1]

    def summary(self, key, earliest, cutoff):
        from bisect import bisect_left
        days, wins, residuals = self.histories.get(key, ([], [0.], [0.]))
        lo, hi = bisect_left(days, earliest), bisect_right(days, cutoff)
        return hi - lo, float(wins[hi] - wins[lo]), float(residuals[hi] - residuals[lo])

    def features(self, target):
        day, surface = _day(target['tourney_date']), str(target['surface'])
        a, b = str(target['player_a_id']), str(target['player_b_id'])
        cutoff = day - timedelta(days=21)
        output = {}
        all_count = [self.summary(('overall', p), date.min, cutoff)[0] for p in (a, b)]
        surface_count = [self.summary(('surface', p, surface), date.min, cutoff)[0] for p in (a, b)]
        for name, counts in [('career', all_count), ('surface_career', surface_count)]:
            output[name + '_log_count_diff'] = log1p(counts[0]) - log1p(counts[1])
            output[name + '_log_count_sum'] = log1p(counts[0]) + log1p(counts[1])
            output[name + '_min_count'] = min(counts)
        for k in K_VALUES:
            overall = [self.rating_at(('overall', k, p), cutoff) for p in (a, b)]
            on_surface = [self.rating_at(('surface', k, p, surface), cutoff) for p in (a, b)]
            shrunk = [r + n / (n + 20.) * (s - r) for r, s, n in zip(overall, on_surface, surface_count)]
            output[f'elo_k{k}_diff'] = overall[0] - overall[1]
            output[f'surface_elo_k{k}_diff'] = on_surface[0] - on_surface[1]
            output[f'shrunk_surface_elo_k{k}_diff'] = shrunk[0] - shrunk[1]
            output[f'blend_elo_k{k}_diff'] = .5 * (overall[0] - overall[1] + on_surface[0] - on_surface[1])
        overall = [self.rating_at(('overall', 32, p), cutoff) for p in (a, b)]
        earlier = [self.rating_at(('overall', 32, p), cutoff - timedelta(days=90)) for p in (a, b)]
        output['elo_k32_mean'] = sum(overall) / 2
        output['elo_k32_trend90_diff'] = (overall[0] - earlier[0]) - (overall[1] - earlier[1])
        for window in WINDOWS:
            for label, scope in [('form', 'overall'), ('surface_form', 'surface')]:
                keys = [(scope, p) if scope == 'overall' else (scope, p, surface) for p in (a, b)]
                stats = [self.summary(key, day - timedelta(days=window), cutoff) for key in keys]
                counts = [s[0] for s in stats]
                rates = [(s[1] + 1.) / (s[0] + 2.) for s in stats]
                residuals = [s[2] / (s[0] + 5.) for s in stats]
                stem = f'{label}_{window}'
                output[stem + '_rate_diff'] = rates[0] - rates[1]
                output[stem + '_residual_diff'] = residuals[0] - residuals[1]
                output[stem + '_log_count_diff'] = log1p(counts[0]) - log1p(counts[1])
                output[stem + '_log_count_sum'] = log1p(counts[0]) + log1p(counts[1])
                output[stem + '_min_count'] = min(counts)
                output[stem + '_variance_sum'] = sum(r * (1 - r) / (n + 3.) for r, n in zip(rates, counts))
        for scope in ('overall', 'surface'):
            gaps, missing = [], []
            for p in (a, b):
                key = (scope, p) if scope == 'overall' else (scope, p, surface)
                days = self.histories.get(key, ([],))[0]
                position = bisect_right(days, cutoff)
                gaps.append(min((day - days[position - 1]).days, 1095) if position else 1095)
                missing.append(int(position == 0))
            output[scope + '_inactivity_log_diff'] = log1p(gaps[0]) - log1p(gaps[1])
            output[scope + '_inactivity_log_sum'] = log1p(gaps[0]) + log1p(gaps[1])
            output[scope + '_unseen_sum'] = sum(missing)
        low, high = sorted((a, b))
        for window in (364, 1095, None):
            n, wins, _ = self.summary(('pair', low, high), day - timedelta(days=window) if window else date.min, cutoff)
            name = str(window) if window else 'career'
            advantage = 2 * (wins + 1.) / (n + 2.) - 1
            output[f'h2h_{name}_rate_diff'] = advantage if a == low else -advantage
            output[f'h2h_{name}_log_count'] = log1p(n)
        rank_a, rank_b = float(target['rank_a']), float(target['rank_b'])
        output.update(reciprocal_rank_diff=1 / rank_a - 1 / rank_b,
                      sqrt_rank_diff=rank_b ** .5 - rank_a ** .5,
                      log_rank_mean=(log(rank_a) + log(rank_b)) / 2,
                      log_rank_abs_gap=abs(log(rank_b) - log(rank_a)))
        for name in ('Hard', 'Clay', 'Grass'):
            output[f'surface_is_{name.lower()}'] = float(surface == name)
        return output


def verify_replacement(base, date_features, round_features, updated):
    if (not base.index.equals(updated.index) or list(base) != list(updated)
            or len(base.columns) != 326 or len(set(REPLACED_FIELDS)) != 21):
        raise AssertionError('Exact old 326-field input layout required')
    assert list(date_features) == list(round_features) and len(date_features.columns) == 75
    assert date_features.index.equals(base.index) and round_features.index.equals(base.index)
    np.testing.assert_allclose(date_features, base[list(date_features)], atol=1e-10, rtol=0)
    unchanged_advanced = [c for c in date_features if c not in CORE_FIELDS]
    np.testing.assert_array_equal(date_features[unchanged_advanced], round_features[unchanged_advanced])
    np.testing.assert_allclose(base.format_elo_diff, base.format_best_of_five * date_features.elo_k32_diff, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(updated[list(CORE_FIELDS)], round_features[list(CORE_FIELDS)])
    np.testing.assert_array_equal(updated.format_elo_diff, base.format_best_of_five * round_features.elo_k32_diff)
    unchanged = [c for c in base if c not in REPLACED_FIELDS]
    assert len(unchanged) == 305
    np.testing.assert_array_equal(updated[unchanged], base[unchanged])
    return dict(replaced_fields=list(REPLACED_FIELDS), unchanged_fields=len(unchanged))


def independent_selection(rows, predictions):
    if (not rows.index.equals(predictions.index) or rows.match_id.duplicated().any()
            or rows.index.duplicated().any() or predictions.columns.duplicated().any()
            or set(predictions) != {*MODES, REFERENCE}):
        raise ValueError('Exact aligned three-model selection inputs required')
    years = rows.season.to_numpy()
    if set(years) != {2020, 2021, 2022}:
        raise ValueError('Only three original OOF seasons may influence selection')
    def choose(mask):
        scores = {name: independent_metrics(rows.a_won.to_numpy()[mask], predictions[name].to_numpy()[mask])
                  for name in predictions}
        allowed = [n for n in scores if scores[n]['mean_log_loss'] <= scores[REFERENCE]['mean_log_loss'] + .005]
        name = min(allowed, key=lambda n: (-scores[n]['correct'], scores[n]['mean_log_loss'], n))
        return name, scores
    early, _ = choose(np.isin(years, (2020, 2021)))
    pooled, _ = choose(np.ones(len(rows), dtype=bool))
    held = years == 2022
    if held.sum() != 2528:
        raise ValueError('Full 2528-row gate required')
    ref = independent_metrics(rows.a_won.to_numpy()[held], predictions[REFERENCE].to_numpy()[held])
    candidate = independent_metrics(rows.a_won.to_numpy()[held], predictions[early].to_numpy()[held])
    gain = candidate['correct'] - ref['correct']
    passed = gain >= 13 and candidate['mean_log_loss'] <= ref['mean_log_loss'] + .005
    return dict(early_selected=early, pooled_selected=pooled, net_correct=gain, gate_passed=bool(passed),
                recommended=pooled if passed else REFERENCE)


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _compare(a, b, tolerance=1e-10):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    error = float(np.max(np.abs(a - b), initial=0.))
    assert error <= tolerance, (error, tolerance)
    return error


def run_audit(out):
    # The production helper is used only for reload checks, never for the
    # independent history, feature, probability, metric or selector calculations.
    from scripts.train_round_order_round13 import predict_round_order

    registry = json.loads((out / 'search_registry.json').read_text())
    manifest = json.loads((out / 'run_manifest.json').read_text())
    for name, digest in manifest['artifact_sha256'].items(): assert _hash(out / name) == digest
    for path, digest in registry['source_sha256'].items(): assert _hash(ROOT / path) == digest
    for name, digest in registry['previous_artifact_sha256'].items():
        assert _hash(ROOT / 'results/round5' / name) == digest
    readiness = ROOT / 'results/round13/pre_fit_readiness.json'
    readiness_check = None
    if readiness.exists():
        prefit = json.loads(readiness.read_text())
        readiness_check = {path: _hash(ROOT / path) == digest for path, digest in prefit['source_sha256'].items()}
        assert all(readiness_check.values())
    path = ROOT / 'data/processed/mens_singles_2006_2025.csv'
    assert _hash(path) == registry['inventory_sha256']
    # Independently select physical data rows using source/season metadata;
    # final-year outcomes are never requested from the combined inventory.
    meta = pd.read_csv(path, usecols=['source', 'season'])
    excluded = set(np.flatnonzero(~(meta.source.eq('tour') & meta.season.between(2006, 2023))) + 1)
    inventory = pd.read_csv(path, skiprows=lambda n: n in excluded,
        dtype={'player_a_id': str, 'player_b_id': str, 'a_won': str})
    target_path = ROOT / 'results/round3/development_targets.csv'
    assert _hash(target_path) == registry['target_sha256']
    rows = pd.read_csv(target_path)
    target_metadata = rows.drop(columns='a_won')
    base = pd.read_csv(ROOT / 'results/round5/development_features.csv')
    assert rows.shape[0] == 36421 and base.shape == (36421, 326)
    records = independent_history(inventory, '2023-12-31')
    assert len(records) == 44164
    independent = {}
    policies = None
    for mode, convention in zip(MODES, ('date', 'round')):
        state = IndependentRatings(records, convention)
        independent[mode] = pd.DataFrame([state.features(r) for r in target_metadata.to_dict('records')], index=rows.index)
        policies = state.decisions
    old, new = [independent[mode] for mode in MODES]
    feature_errors = {'old': _compare(old, base[list(old)])}
    saved_replacements = np.load(out / 'feature_replacements.npz', allow_pickle=False)
    assert np.array_equal(saved_replacements['match_id'], rows.match_id.to_numpy(str))
    assert list(saved_replacements['columns']) == registry['replacements']
    assert set(saved_replacements['columns']) == set(REPLACED_FIELDS)
    reordered = base.copy()
    reordered.loc[:, list(saved_replacements['columns'])] = saved_replacements['values']
    rebuilt = base.copy()
    rebuilt.loc[:, list(CORE_FIELDS)] = new[list(CORE_FIELDS)]
    rebuilt['format_elo_diff'] = base.format_best_of_five * new.elo_k32_diff
    feature_errors['new'] = _compare(reordered[list(REPLACED_FIELDS)], rebuilt[list(REPLACED_FIELDS)])
    verify_replacement(base, old, new, rebuilt)
    untouched = [c for c in base if c not in REPLACED_FIELDS]
    assert np.array_equal(reordered[untouched], base[untouched])
    metadata = json.loads((out / 'feature_metadata.json').read_text())
    assert metadata['target_rows'] == 36421 and metadata['source_rows'] == 44164
    assert metadata['unchanged_columns'] == 305 and metadata['unchanged_columns_exact'] is True
    ledger = metadata['new_advanced_metadata']['edition_policies']
    assert len(ledger) == len(policies)
    reason_names = {'round_robin': 'round_robin_present', 'unknown_round': 'unknown_round',
                    'duplicate_player_round': 'player_repeated_in_round',
                    'played_after_loss': 'knockout_loss_followed_by_later_round',
                    'shared_player_across_events': 'same_date_cross_edition_player'}
    for event in ledger:
        decision = policies[event['tourney_id']]
        assert (event['applied_policy'] == 'event_round_batch') == decision['eligible']
        assert event['history_rows'] == decision['matches'] and event['date'] == decision['day'].isoformat()
        assert set(event['fallback_reasons']) == {reason_names[r] for r in decision['reasons']}
    assert sum(p['eligible'] for p in policies.values()) == 1112
    oof = pd.read_csv(out / 'oof_predictions.csv')
    valid = pd.read_csv(out / 'validation_predictions.csv')
    old_oof = pd.read_csv(ROOT / 'results/round5/oof_predictions.csv')
    old_valid = pd.read_csv(ROOT / 'results/round5/validation_predictions.csv')
    for expected, observed in [(rows[rows.season.isin([2020, 2021, 2022])], oof), (rows[rows.season.eq(2023)], valid)]:
        assert expected[['match_id', 'season', 'a_won']].reset_index(drop=True).equals(observed[['match_id', 'season', 'a_won']])
    selected = independent_selection(oof, oof[[*MODES, REFERENCE]])
    frozen = json.loads((out / 'frozen_selection.json').read_text())
    assert frozen['procedure_gate']['early_selection']['choice'] == selected['early_selected']
    assert frozen['pooled_selection']['choice'] == selected['pooled_selected']
    assert frozen['recommendation'] == selected['recommended'] and frozen['procedure_gate']['net_correct'] == selected['net_correct']
    assert (frozen['procedure_gate']['procedure'] == 'adopt_accuracy_model') == selected['gate_passed']
    freeze = json.loads((out / 'pre2023_freeze.json').read_text())
    assert freeze['frozen_selection_sha256'] == _hash(out / 'frozen_selection.json')
    assert freeze['oof_predictions_sha256'] == _hash(out / 'oof_predictions.csv')
    errors = dict(probability=0., old_control=0., transform=0., symmetry=0., batching=0., interval=0.)
    fit_checks = []
    for year in (2020, 2021, 2022, 2023):
        bundle = joblib.load(out / f'model_{year}.joblib')
        assert bundle['registry'] == registry and bundle['year'] == year
        fit, cutoff = independent_outer_indices(rows, year)
        valid_mask = rows.season.eq(year)
        assert bundle['training_match_ids'] == rows.match_id[fit].tolist()
        saved = valid if year == 2023 else oof[oof.season.eq(year)]
        previous = old_valid if year == 2023 else old_oof[old_oof.season.eq(year)]
        prediction = predict_round_order(bundle, base[valid_mask], reordered[valid_mask])
        errors['probability'] = max(errors['probability'], _compare(prediction, saved[list(prediction)]))
        assert np.array_equal(prediction.to_numpy() >= .5, saved[list(prediction)].to_numpy() >= .5)
        _compare(saved[REFERENCE], previous[REFERENCE])
        if year == 2023:
            final = joblib.load(out / 'frozen_models.joblib')
            assert final['frozen_selection_sha256'] == freeze['frozen_selection_sha256']
            _compare(prediction, predict_round_order(final, base[valid_mask], reordered[valid_mask]))
        for mode, matrix in zip(MODES, (base, reordered)):
            model = bundle['models'][mode]
            assert model.spec == registry['base_spec'] and model.design_width_ == 256
            assert model.residual_training_match_ids_ == tuple(rows.loc[fit, 'match_id'])
            assert model.residual_training_fingerprint_ == independent_fingerprint(matrix.loc[fit], rows.loc[fit], model.spec['columns'])
            assert model.residual_transform_sha256_ == _transform_hash(model)
            errors['transform'] = max(errors['transform'], audit_transform(model, matrix.loc[fit]))
            design = independent_design(model, matrix[valid_mask])
            probability = np.clip(expit(design @ model.estimator_.coef_[0]), 1e-8, 1 - 1e-8)
            errors['probability'] = max(errors['probability'], _compare(probability, saved[mode]))
            assert np.array_equal(probability >= .5, saved[mode].to_numpy() >= .5)
            if mode == MODES[0]:
                errors['old_control'] = max(errors['old_control'], _compare(probability, previous['all_inputs_spline_C0.01']))
                assert np.array_equal(probability >= .5, previous['all_inputs_spline_C0.01'].to_numpy() >= .5)
            raw = np.array([expectation(value) for value in matrix.loc[valid_mask, 'elo_k32_diff']])
            _compare(raw, saved['raw_k32_' + mode])
            train_design = independent_design(model, matrix.loc[fit])
            beta = model.estimator_.coef_[0]
            weights = 2. ** (-(rows.loc[fit, 'season'].max() - rows.loc[fit, 'season'].to_numpy()) / 3.)
            gradient = train_design.T @ (weights * (expit(train_design @ beta) - rows.loc[fit, 'a_won'])) + beta / .01
            fit_checks.append(dict(year=year, mode=mode, rows=len(fit), cutoff=cutoff,
                                   max_weight_scaled_gradient=float(np.max(np.abs(gradient)) / weights.sum())))
        a, b = base[valid_mask].copy(), reordered[valid_mask].copy()
        odd = [c for c in base if c.endswith('_diff')]
        a[odd] *= -1; b[odd] *= -1
        mirrored = predict_round_order(bundle, a, b)
        errors['symmetry'] = max(errors['symmetry'], _compare(prediction + mirrored, np.ones(prediction.shape)))
        q = np.flatnonzero(valid_mask)
        batched = pd.concat([predict_round_order(bundle, base.iloc[ix], reordered.iloc[ix]) for ix in np.array_split(q, 4)])
        errors['batching'] = max(errors['batching'], _compare(batched, prediction))
        reverse = predict_round_order(bundle, base.loc[valid_mask].iloc[::-1], reordered.loc[valid_mask].iloc[::-1]).iloc[::-1]
        _compare(reverse, prediction)
        assert np.array_equal(batched.to_numpy() >= .5, prediction.to_numpy() >= .5)
        assert np.array_equal(reverse.to_numpy() >= .5, prediction.to_numpy() >= .5)
    table = pd.read_csv(out / 'validation_comparison.csv')
    assert len(table) == 7
    for record in table.to_dict('records'):
        for key, value in independent_metrics(valid.a_won, valid[record['model']]).items(): _compare(record[key], value, 1e-12)
        _compare(record['brier'], np.mean((valid.a_won - valid[record['model']]) ** 2), 1e-12)
    cv = pd.read_csv(out / 'temporal_cv.csv')
    assert len(cv) == 15
    for record in cv.to_dict('records'):
        subset = oof[oof.season.eq(record['year'])]
        for key, value in independent_metrics(subset.a_won, subset[record['model']]).items():
            _compare(record['rows' if key == 'matches' else key], value, 1e-12)
    _compare(valid.rank_reference, old_valid.rank_reference)
    _compare(valid.previous_round5_exploration, old_valid.accuracy_grid_blend)
    matched = pd.read_csv(out / 'matched_controls.csv')
    for record in matched.to_dict('records'):
        subset = valid if record['year'] == 2023 else oof[oof.season.eq(record['year'])]
        a, b = subset[record['candidate']], subset[record['control']]
        ma, mb = independent_metrics(subset.a_won, a), independent_metrics(subset.a_won, b)
        assert record['net_correct'] == ma['correct'] - mb['correct']
        assert record['classifications_changed'] == int(np.count_nonzero((a >= .5) != (b >= .5)))
        _compare(record['loss_change'], ma['mean_log_loss'] - mb['mean_log_loss'], 1e-12)
    summary = json.loads((out / 'summary.json').read_text())
    for key, interval in summary['matched_intervals'].items():
        candidate, control = key.split('_vs_')
        for loss in (False, True):
            actual = independent_interval(valid, valid[control], valid[candidate], loss=loss)
            saved = interval['log_loss' if loss else 'accuracy']
            errors['interval'] = max(errors['interval'], _compare(actual['ci95'], saved['ci95'], 1e-12))
            _compare(actual['mean'], saved['mean_log_loss_reduction' if loss else 'accuracy_improvement'], 1e-12)
    result = dict(status='passed', development_rows=36421, oof_rows=6130, validation_rows=2588,
        historical_rows=44164, independent_editions=len(policies), safe_round_editions=1112,
        fallback_editions=5, replaced_columns=21, bitwise_unchanged_columns=305,
        feature_reconstruction_errors=feature_errors, maximum_errors=errors,
        saved_models_checked=8, saved_model_fits_replayed=0, independent_selection=selected,
        fit_checks=fit_checks, pre_fit_source_hashes_unchanged=readiness_check,
        source_sha256=registry['source_sha256'], artifact_sha256=manifest['artifact_sha256'],
        audit_code_sha256=_hash(Path(__file__)), final_test_evaluated=False, limits=[
            'Rebuilt both 75-column rating blocks and audited 21-field lineage; the other old inputs were hash-bound, not rebuilt.',
            'Recomputed predictions and training gradients from saved estimators without replaying optimization.',
            'Partial round order is not an actual match-time source; all results retain the existing T-minus-21 convention.',
            'Repeated development gate and 2023 comparisons remain exploratory.'])
    (out / 'artifact_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result


if __name__ == '__main__':
    import argparse
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/round13/ordering')
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        result = run_audit(args.output)
    print(json.dumps({key: result[key] for key in ('status', 'feature_reconstruction_errors', 'maximum_errors')}))
