"""Outcome-free, same-cutoff multi-book inputs; canonical identities required.

This module does not certify a provider's timestamps or map source player IDs.
Pass only previously verified match/player mappings. No outcome column is used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit

TARGET_COLUMNS = ['match_id', 'season', 'player_a_id', 'player_b_id',
                  'prediction_time_utc', 'match_start_utc']
QUOTE_COLUMNS = ['match_id', 'player_a_id', 'player_b_id', 'bookmaker', 'market',
                 'quote_time_utc', 'odds_a', 'odds_b']


def utc_times(values):
    """Reject implicit local time; timezone must be explicit on every record."""
    parsed = []
    for value in values:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp) or timestamp.tzinfo is None:
            raise ValueError('Explicit timezone required on all timestamps')
        parsed.append(timestamp.tz_convert('UTC'))
    return pd.Series(pd.DatetimeIndex(parsed, tz='UTC'), index=values.index)


def snapshot_features(targets, quotes, *, primary='pinnacle', max_age_hours=48):
    """Latest valid quote per book at a declared cutoff, with no row dropping.

    The primary and consensus columns use the same decision time. Consensus is
    enabled only with the primary plus another bookmaker. Missing rows retain
    neutral placeholders and an explicit flag for exact external fallback.
    """
    if (targets.empty or targets.columns.duplicated().any() or quotes.columns.duplicated().any()
            or not set(TARGET_COLUMNS).issubset(targets) or not set(QUOTE_COLUMNS).issubset(quotes)):
        raise ValueError('Nonempty targets and complete unique schemas required')
    t, q = targets[TARGET_COLUMNS].copy(), quotes[QUOTE_COLUMNS].copy()
    if not np.isfinite(max_age_hours) or max_age_hours <= 0:
        raise ValueError('Positive finite maximum quote age required')
    if not t.season.isin([2021, 2022, 2023]).all():
        raise ValueError('Only 2021–2023 development targets are permitted')
    if t.match_id.isna().any() or t.match_id.duplicated().any():
        raise ValueError('Unique target match IDs required')
    for frame in (t, q):
        for col in ('match_id', 'player_a_id', 'player_b_id'):
            if frame[col].isna().any():
                raise ValueError('Missing canonical identity')
            frame[col] = frame[col].astype(str)
    if t.match_id.duplicated().any() or t.player_a_id.eq(t.player_b_id).any():
        raise ValueError('Distinct canonical match/player identities required')
    t['cutoff'] = utc_times(t.prediction_time_utc)
    t['start'] = utc_times(t.match_start_utc)
    if (t.cutoff.ge(t.start).any() or t.start.dt.year.gt(2023).any()
            or t.cutoff.dt.year.gt(2023).any()):
        raise ValueError('Prediction must precede the match; final holdout is closed')
    calendar_year = t.start.dt.year
    season_valid = (calendar_year.eq(t.season) |
                    (calendar_year.eq(t.season-1) & t.start.dt.month.eq(12)
                     & t.start.dt.day.ge(25)))
    if not season_valid.all():
        raise ValueError('Match time and season disagree')
    if q.bookmaker.isna().any() or not q.market.eq('match_winner').all():
        raise ValueError('Named bookmakers and paired match-winner odds required')
    q['bookmaker'] = q.bookmaker.astype(str).str.strip().str.casefold()
    if q.bookmaker.eq('').any():
        raise ValueError('Empty bookmaker')
    primary = primary.strip().casefold()
    if not primary:
        raise ValueError('Primary bookmaker required')
    if not q.match_id.isin(t.match_id).all():
        raise ValueError('Quotes must map to declared targets')
    merged = q.merge(t[['match_id', 'player_a_id', 'player_b_id', 'cutoff']],
                     on='match_id', suffixes=('', '_target'), validate='many_to_one')
    if not (merged.player_a_id.eq(merged.player_a_id_target)
            & merged.player_b_id.eq(merged.player_b_id_target)).all():
        raise ValueError('Quote orientation does not match canonical player A/B')
    merged['timestamp'] = utc_times(merged.quote_time_utc)
    timely = (merged.timestamp.le(merged.cutoff) &
              merged.timestamp.ge(merged.cutoff-pd.Timedelta(hours=max_age_hours)))
    usable = merged.loc[timely].copy()
    for side in ('a', 'b'):
        usable[f'odds_{side}'] = pd.to_numeric(usable[f'odds_{side}'], errors='coerce')
    valid = np.isfinite(usable[['odds_a', 'odds_b']]).all(axis=1) & usable[['odds_a', 'odds_b']].gt(1).all(axis=1)
    invalid_count = int((~valid).sum())
    usable = usable.loc[valid].copy()
    keys = ['match_id', 'bookmaker', 'timestamp']
    # Two providers' aliases for one company must be canonicalized upstream.
    conflicts = usable.groupby(keys)[['odds_a', 'odds_b']].nunique()
    if conflicts.gt(1).any(axis=None):
        raise ValueError('Conflicting quotes at the same bookmaker/timestamp')
    usable = usable.drop_duplicates(keys).sort_values('timestamp')
    latest = usable.drop_duplicates(['match_id', 'bookmaker'], keep='last').copy()
    implied_a = 1/latest.odds_a
    latest['p_a'] = implied_a/(implied_a+1/latest.odds_b)
    groups = {key: group for key, group in latest.groupby('match_id')}
    records = []
    for row in t.itertuples():
        group = groups.get(row.match_id)
        primary_p, count, std, spread = .5, 0, 0., 0.
        has_primary, has_multi, consensus = False, False, .5
        if group is not None:
            probabilities = group.p_a.to_numpy()
            count = len(group)
            std, spread = float(np.std(probabilities)), float(np.ptp(probabilities))
            primary_row = group.loc[group.bookmaker.eq(primary)]
            has_primary = not primary_row.empty
            if has_primary:
                primary_p = float(primary_row.p_a.iloc[0])
                consensus = primary_p
                has_multi = count >= 2
                if has_multi:
                    consensus = float(np.mean(probabilities))
        z_primary = float(logit(np.clip(primary_p, 1e-12, 1-1e-12)))
        z_mean = float(logit(np.clip(consensus, 1e-12, 1-1e-12)))
        records.append(dict(primary_probability=primary_p, consensus_probability=consensus,
                            primary_available=int(has_primary), multibook_available=int(has_multi),
                            bookmaker_count=count, disagreement_std=std, disagreement_range=spread,
                            primary_logit_diff=z_primary, consensus_logit_diff=z_mean,
                            consensus_shift_diff=z_mean-z_primary))
    features = pd.DataFrame(records, index=targets.index)
    audit = dict(targets=len(t), input_quotes=len(q), outside_time_window=int((~timely).sum()),
                 invalid_paired_odds=invalid_count, selected_quotes=len(latest),
                 primary_covered=int(features.primary_available.sum()),
                 multibook_covered=int(features.multibook_available.sum()),
                 max_age_hours=max_age_hours, final_test_evaluated=False)
    return features, latest[['match_id', 'bookmaker', 'timestamp', 'odds_a', 'odds_b', 'p_a']], audit


def raw_comparison(features, fallback):
    """Matched primary/consensus forecasts with an identical exact fallback."""
    fallback = np.asarray(fallback, dtype=float)
    if (fallback.shape != (len(features),) or not np.isfinite(fallback).all()
            or not ((fallback > 0) & (fallback < 1)).all()):
        raise ValueError('Aligned finite interior fallback probabilities required')
    primary = np.where(features.primary_available.eq(1), features.primary_probability, fallback)
    multi = np.where(features.multibook_available.eq(1), features.consensus_probability, primary)
    return pd.DataFrame(dict(primary=primary, consensus=multi), index=features.index)


def correction_features(features, history_logit):
    """Three bounded-scope odd terms for a later matched residual experiment.

    Spread is even under swapping players, so it must interact with a signed
    strength measure. No training is performed here, and missing multi-book
    rows have zero new correction terms.
    """
    history_logit = np.asarray(history_logit, dtype=float)
    if history_logit.shape != (len(features),) or not np.isfinite(history_logit).all():
        raise ValueError('Aligned finite historical logits required')
    available = features.multibook_available.to_numpy()
    spread = features.disagreement_std.to_numpy()*available
    return pd.DataFrame(dict(
        multibook_consensus_shift_diff=features.consensus_shift_diff.to_numpy()*available,
        multibook_price_spread_diff=features.primary_logit_diff.to_numpy()*spread,
        multibook_history_spread_diff=history_logit*spread,
    ), index=features.index)
