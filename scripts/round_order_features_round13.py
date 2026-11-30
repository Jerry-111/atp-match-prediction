"""Matched core-Elo updates within already T-21-eligible Tour history.

Tournament rounds establish only an internal knockout partial order. They do
not create match timestamps, admit additional outcomes, or order different
players within a round. The original date-batch implementation is retained as
an explicit reconstruction control. Other rating banks are not recomputed.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from scripts.advanced_features import (
    ELO_INITIAL, ELO_K, HISTORY_LAG_DAYS, HistoricalState, RatingHistory,
    ResultHistory, _date, elo_probability,
)
from scripts.multilevel_features import _season_date

MODES = ('old_date_batch', 'safe_event_round_batch')
ROUND_ORDER = {r: i for i, r in enumerate(('R128', 'R64', 'R32', 'R16', 'QF', 'SF', 'F'))}
REBUILD_ATOL = 1e-10
CORE_ELO_COLUMNS = tuple(
    f'{prefix}elo_k{k}_diff' for k in ELO_K
    for prefix in ('', 'surface_', 'shrunk_surface_', 'blend_')
) + ('elo_k32_mean', 'elo_k32_trend90_diff') + tuple(
    f'{scope}_{window}_residual_diff' for window in (90, 364, 728)
    for scope in ('form', 'surface_form')
)
REPLACED_COLUMNS = CORE_ELO_COLUMNS + ('format_elo_diff',)
HISTORY_COLUMNS = ('source', 'season', 'match_id', 'tourney_id', 'tourney_date',
                   'surface', 'round', 'player_a_id', 'player_b_id', 'a_won')
TARGET_COLUMNS = ('season', 'match_id', 'tourney_date', 'player_a_id',
                  'player_b_id', 'surface', 'rank_a', 'rank_b')


def _hash_ids(ids):
    return hashlib.sha256('\n'.join(sorted(map(str, ids))).encode()).hexdigest()


def load_tour_history(path):
    """Parse final-test metadata only, then read outcomes only for Tour 2006-23.

    The published combined inventory is already redacted. This additional
    two-pass reader does not even parse its final-year outcome cells. No annual
    raw file, network request, feature build or model fit occurs here.
    """
    path = Path(path)
    meta = pd.read_csv(path, usecols=['source', 'season'])
    seasons = pd.to_numeric(meta.season, errors='coerce')
    keep = meta.source.eq('tour') & seasons.between(2006, 2023)
    accepted_lines = set(np.flatnonzero(keep.to_numpy()) + 1)
    result = pd.read_csv(path, usecols=list(HISTORY_COLUMNS),
                         skiprows=lambda row: row != 0 and row not in accepted_lines,
                         dtype={'match_id': str, 'tourney_id': str,
                                'player_a_id': str, 'player_b_id': str})
    if len(result) != int(keep.sum()):
        raise ValueError('Two-pass inventory selection changed row count')
    result.attrs.update(loader='metadata-first two-pass Tour 2006-2023',
                        metadata_rows=len(meta), selected_history_rows=len(result),
                        outcome_seasons_parsed=sorted(result.season.unique().tolist()),
                        final_test_outcomes_parsed=False)
    return result


def _targets(targets):
    if (not isinstance(targets, pd.DataFrame) or targets.empty
            or targets.columns.duplicated().any() or not targets.index.is_unique
            or not set(TARGET_COLUMNS).issubset(targets)):
        raise ValueError('Nonempty unique development target metadata required')
    # Outcomes, target rounds and technical statistics are deliberately not read.
    frame = targets.loc[:, list(TARGET_COLUMNS)].copy()
    seasons = pd.to_numeric(frame.season, errors='coerce')
    if (not seasons.between(2009, 2023).all()
            or not np.equal(seasons, np.floor(seasons)).all()):
        raise ValueError('Targets must be development seasons 2009-2023')
    if frame.match_id.isna().any() or frame.match_id.duplicated().any():
        raise ValueError('Unique nonmissing target match IDs required')
    for row in frame.itertuples():
        _season_date(_date(row.tourney_date), int(row.season))
        if (pd.isna(row.player_a_id) or pd.isna(row.player_b_id)
                or str(row.player_a_id) == str(row.player_b_id)
                or row.surface not in ('Hard', 'Clay', 'Grass')):
            raise ValueError('Distinct target players and known surface required')
        ranks = np.asarray([row.rank_a, row.rank_b], dtype=float)
        if not np.isfinite(ranks).all() or np.any(ranks <= 0):
            raise ValueError('Finite positive target ranks required')
    return frame


def _history(inventory):
    if (not isinstance(inventory, pd.DataFrame) or inventory.columns.duplicated().any()
            or not {'source', 'season'}.issubset(inventory)):
        raise ValueError('Published inventory source/year metadata required')
    seasons = pd.to_numeric(inventory.season, errors='coerce')
    mask = inventory.source.eq('tour') & seasons.between(2006, 2023)
    # Held-out or other-source payloads are excluded before IDs/dates/labels.
    if not set(HISTORY_COLUMNS).issubset(inventory):
        raise ValueError('Incomplete historical schema')
    history = inventory.loc[mask, list(HISTORY_COLUMNS)].copy()
    if history.match_id.isna().any() or history.match_id.astype(str).duplicated().any():
        raise ValueError('Unique nonmissing historical match IDs required')
    records = []
    event_metadata = {}
    for row in history.itertuples():
        season = float(row.season)
        if not np.isfinite(season) or season != int(season):
            raise ValueError('Integer historical seasons required')
        day = _date(row.tourney_date)
        _season_date(day, int(season))
        if pd.isna(row.tourney_id) or not str(row.tourney_id).strip():
            raise ValueError('A historical edition ID is required')
        event = (int(season), str(row.tourney_id))
        surface = str(row.surface)
        metadata = (day, surface)
        if event in event_metadata and event_metadata[event] != metadata:
            raise ValueError('One date and surface per complete season-edition required')
        event_metadata[event] = metadata
        if surface not in ('Hard', 'Clay', 'Grass'):
            raise ValueError('Historical surface must match the original Tour bank')
        if pd.isna(row.player_a_id) or pd.isna(row.player_b_id):
            raise ValueError('Historical player IDs must be nonmissing')
        a, b = str(row.player_a_id), str(row.player_b_id)
        won = float(row.a_won)
        if a == b or won not in (0., 1.):
            raise ValueError('Distinct historical players and binary outcomes required')
        records.append((day, str(row.match_id), a, b, won, surface, event, str(row.round)))
    # Identical order to HistoricalState's six-element record tuple: IDs unique.
    records.sort(key=lambda r: r[:6])
    return history, records


def _edition_reasons(rows):
    reasons = []
    rounds = {r[7] for r in rows}
    if 'RR' in rounds:
        reasons.append('round_robin_present')
    if rounds - set(ROUND_ORDER) - {'RR'}:
        reasons.append('unknown_round')
    appearances = defaultdict(list)
    for row in rows:
        stage, a, b, won = row[7], row[2], row[3], row[4]
        appearances[a].append((stage, won))
        appearances[b].append((stage, 1-won))
    if any(len({r for r, _ in values}) != len(values) for values in appearances.values()):
        reasons.append('player_repeated_in_round')
    for values in appearances.values():
        known = [(ROUND_ORDER[r], win) for r, win in values if r in ROUND_ORDER]
        if any(not win and any(later > stage for later, _ in known) for stage, win in known):
            reasons.append('knockout_loss_followed_by_later_round')
            break
    return reasons


def _policy(records, mode):
    editions, date_fallbacks, day_policies = [], [], {}
    for day, grouped in groupby(records, key=lambda r: r[0]):
        day_rows = list(grouped)
        events, player_events = defaultdict(list), defaultdict(set)
        for row in day_rows:
            events[row[6]].append(row)
            player_events[row[2]].add(row[6]); player_events[row[3]].add(row[6])
        conflicts = sorted(p for p, e in player_events.items() if len(e) > 1)
        if conflicts:
            date_fallbacks.append(dict(date=day.isoformat(),
                reason='player_in_multiple_same_date_editions', players=conflicts,
                editions=[list(e) for e in sorted(events)], history_rows=len(day_rows)))
        batches = []
        for event, event_rows in sorted(events.items()):
            reasons = _edition_reasons(event_rows)
            if conflicts:
                reasons.append('same_date_cross_edition_player')
            apply_rounds = mode == 'safe_event_round_batch' and not reasons
            editions.append(dict(season=event[0], tourney_id=event[1], date=day.isoformat(),
                surface=event_rows[0][5], history_rows=len(event_rows),
                fallback_reasons=reasons,
                applied_policy='event_round_batch' if apply_rounds else 'date_batch'))
            if apply_rounds:
                for stage in sorted({r[7] for r in event_rows}, key=ROUND_ORDER.get):
                    batches.append([r for r in event_rows if r[7] == stage])
            else:
                batches.append(event_rows)
        # Same-day inter-edition dependencies prohibit even event ordering.
        day_policies[day] = [day_rows] if conflicts or mode == 'old_date_batch' else batches
    return day_policies, editions, date_fallbacks


class RoundOrderHistoricalState(HistoricalState):
    """Use the original feature formulas; change only rating update batches."""

    def __init__(self, inventory, mode):
        if mode not in MODES:
            raise ValueError('Unknown core-Elo update mode')
        history, records = _history(inventory)
        policies, editions, date_fallbacks = _policy(records, mode)
        self.metadata = dict(version=1, update_mode=mode, history_lag_days=21,
            history_first_season=2006, history_last_season=2023,
            history_rows=len(records), history_match_ids_sha256=_hash_ids(r[1] for r in records),
            source_loader=inventory.attrs, core_elo_columns=list(CORE_ELO_COLUMNS),
            replaced_full_input_columns=list(REPLACED_COLUMNS),
            residual_expected_rating='overall K32 for both overall and surface residual families',
            history_dates='Unchanged nominal tournament date; no fabricated match timestamps',
            edition_policies=editions, date_fallbacks=date_fallbacks,
            edition_count=len(editions),
            applied_round_edition_count=sum(e['applied_policy']=='event_round_batch' for e in editions),
            fallback_reason_counts=dict(Counter(r for e in editions for r in e['fallback_reasons'])),
            final_test_outcomes_used=False)
        if mode == 'old_date_batch':
            super().__init__(history)
            return
        self.overall, self.surface, self.pair = (defaultdict(ResultHistory) for _ in range(3))
        self.ratings = {k: defaultdict(RatingHistory) for k in ELO_K}
        self.surface_ratings = {k: defaultdict(RatingHistory) for k in ELO_K}
        current = {k: defaultdict(lambda: ELO_INITIAL) for k in ELO_K}
        surface_current = {k: defaultdict(lambda: ELO_INITIAL) for k in ELO_K}
        for day, grouped in groupby(records, key=lambda r: r[0]):
            day_rows = list(grouped)
            residuals = {}
            for batch in policies[day]:
                changes = {k: defaultdict(float) for k in ELO_K}
                surface_changes = {k: defaultdict(float) for k in ELO_K}
                for _, identifier, a, b, won, surface, _, _ in batch:
                    residuals[identifier] = won-elo_probability(current[32][a]-current[32][b])
                    for k in ELO_K:
                        change = k*(won-elo_probability(current[k][a]-current[k][b]))
                        changes[k][a] += change; changes[k][b] -= change
                        change = k*(won-elo_probability(surface_current[k][a, surface]-surface_current[k][b, surface]))
                        surface_changes[k][a, surface] += change
                        surface_changes[k][b, surface] -= change
                for k in ELO_K:
                    for player, delta in changes[k].items():
                        current[k][player] += delta
                    for key, delta in surface_changes[k].items():
                        surface_current[k][key] += delta
            # Preserve original record/cumulative-sum order, even when updates
            # used the separate knockout partial order. All dates remain day.
            touched, surface_touched = set(), set()
            for _, identifier, a, b, won, surface, _, _ in day_rows:
                residual = residuals[identifier]
                self.overall[a].record(day, won, residual)
                self.overall[b].record(day, 1-won, -residual)
                self.surface[a, surface].record(day, won, residual)
                self.surface[b, surface].record(day, 1-won, -residual)
                low, high = sorted((a, b))
                self.pair[low, high].record(day, won if a == low else 1-won)
                touched.update((a, b)); surface_touched.update(((a, surface), (b, surface)))
            for k in ELO_K:
                for player in sorted(touched):
                    self.ratings[k][player].record(day, current[k][player])
                for key in sorted(surface_touched):
                    self.surface_ratings[k][key].record(day, surface_current[k][key])


def build_round_order_features(targets, inventory, *, mode='old_date_batch'):
    """Return the unchanged 75-column advanced schema in exact target order."""
    queries = _targets(targets)
    state = RoundOrderHistoricalState(inventory, mode)
    result = pd.DataFrame([state.features(r) for r in queries.to_dict('records')], index=queries.index)
    if result.shape[1] != 75 or not np.isfinite(result.to_numpy()).all():
        raise ValueError('Unexpected or nonfinite original advanced feature schema')
    result.attrs.update(state.metadata)
    result.attrs['odd_columns'] = [c for c in result if c.endswith('_diff')]
    result.attrs['target_match_ids_sha256'] = _hash_ids(queries.match_id)
    return result


def replace_round_order_inputs(base_features, old_features, new_features):
    """Check the full old block; replace only 20 core fields plus format×Elo.

    The caller keeps base_features itself for the bitwise original control.
    No raw metadata or labels are read by this replacement operation.
    """
    frames = (base_features, old_features, new_features)
    if (any(not isinstance(f, pd.DataFrame) or f.empty or f.columns.duplicated().any() for f in frames)
            or not base_features.index.equals(old_features.index)
            or not base_features.index.equals(new_features.index)
            or list(old_features) != list(new_features)
            or len(base_features.columns) != 326 or len(old_features.columns) != 75
            or not set(old_features).issubset(base_features)
            or not set(REPLACED_COLUMNS).issubset(base_features)):
        raise ValueError('Aligned original 326/75/75 schemas required')
    if any(not np.isfinite(f.to_numpy(dtype=float)).all() for f in frames):
        raise ValueError('Finite historical inputs required')
    if not base_features.format_best_of_five.isin((0, 1)).all():
        raise ValueError('Frozen format flag must be binary')
    errors = np.abs(old_features.to_numpy()-base_features[list(old_features)].to_numpy())
    old_error = float(errors.max())
    format_expected = base_features.format_best_of_five.to_numpy()*old_features.elo_k32_diff.to_numpy()
    format_error = float(np.max(np.abs(format_expected-base_features.format_elo_diff.to_numpy())))
    if old_error > REBUILD_ATOL or format_error > REBUILD_ATOL:
        raise ValueError(f'Original advanced/format reconstruction differs: {old_error}, {format_error}')
    unaffected_advanced = [c for c in old_features if c not in CORE_ELO_COLUMNS]
    if not np.array_equal(old_features[unaffected_advanced].to_numpy(), new_features[unaffected_advanced].to_numpy()):
        raise ValueError('Round order changed a non-Elo advanced field')
    result = base_features.copy()
    result.loc[:, list(CORE_ELO_COLUMNS)] = new_features.loc[:, list(CORE_ELO_COLUMNS)]
    result['format_elo_diff'] = result.format_best_of_five*result.elo_k32_diff
    unaffected = [c for c in result if c not in REPLACED_COLUMNS]
    if len(unaffected) != 305 or not np.array_equal(result[unaffected].to_numpy(), base_features[unaffected].to_numpy()):
        raise ValueError('Independent historical inputs changed')
    result.attrs.update(new_features.attrs)
    result.attrs.update(old_advanced_rebuild_max_abs_error=old_error,
        old_format_rebuild_max_abs_error=format_error, rebuild_atol=REBUILD_ATOL,
        unchanged_full_input_columns=unaffected, unchanged_full_input_column_count=305,
        column_lineage={**{c: 'core Elo bank via original HistoricalState.features' for c in CORE_ELO_COLUMNS},
                        'format_elo_diff': 'format_best_of_five * elo_k32_diff'},
        old_control_policy='Use original base326 unchanged, not this replacement return value')
    return result
