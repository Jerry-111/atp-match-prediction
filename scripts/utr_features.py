"""Historical official UTR inputs and a one-coefficient odds correction.

Timestamps and identity evidence remain provider/importer claims. This module
checks their declared structure and temporal consistency, not their truth.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

RATING_COLUMNS = ['player_id', 'utr_player_id', 'rating_time_utc',
                  'published_time_utc', 'rating', 'rating_type', 'source_id']
QUERY_COLUMNS = ['match_id', 'season', 'player_a_id', 'player_b_id',
                 'prediction_time_utc']


def utc(values):
    parsed = []
    for value in values:
        stamp = pd.Timestamp(value)
        if pd.isna(stamp) or stamp.tzinfo is None:
            raise ValueError('Every timestamp must include an explicit timezone')
        parsed.append(stamp.tz_convert('UTC'))
    return pd.Series(pd.DatetimeIndex(parsed, tz='UTC'), index=values.index)


def identifiers(frame, columns):
    for col in columns:
        if frame[col].isna().any():
            raise ValueError(f'Missing identity: {col}')
        frame[col] = frame[col].astype(str).str.strip()
        if frame[col].eq('').any():
            raise ValueError(f'Empty identity: {col}')


def load_ratings(csv_path, manifest_path):
    """Load a pinned, attested historical export; template attestations fail."""
    csv_path, manifest_path = Path(csv_path), Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if manifest.get('schema_version') != 1 or manifest.get('ratings_csv_sha256') != digest:
        raise ValueError('UTR schema version or CSV SHA-256 mismatch')
    for key in ('historical_as_published', 'identity_mapping_verified'):
        if manifest.get(key) is not True:
            raise ValueError(f'Required historical-data attestation: {key}')
    if not isinstance(manifest.get('permitted_use'), str) or not manifest['permitted_use'].strip():
        raise ValueError('Document the source permission/use basis')
    sources = manifest.get('sources', {})
    if not isinstance(sources, dict) or not sources:
        raise ValueError('Source URL and historical-availability evidence required')
    for source in sources.values():
        if not isinstance(source, dict) or any(
                not isinstance(source.get(key), str) or not source[key].strip()
                for key in ('url', 'availability_evidence')):
            raise ValueError('Incomplete historical source evidence')
    ratings = pd.read_csv(csv_path, dtype={col: str for col in
                          ['player_id', 'utr_player_id', 'rating_type', 'source_id']})
    if 'source_id' not in ratings or not ratings.source_id.isin(sources).all():
        raise ValueError('Every rating must reference a documented source')
    return ratings, manifest


def historical_features(queries, ratings, *, max_age_days=365):
    """Latest published eligible rating, preserving every target and A/B order.

    effective date <= publication date <= cutoff. At a cutoff, choose the most
    recent effective date, then the latest eligible publication of that date.
    Future revisions cannot displace a previously published snapshot.
    """
    if (queries.empty or queries.columns.duplicated().any()
            or ratings.columns.duplicated().any()
            or not set(QUERY_COLUMNS).issubset(queries)
            or not set(RATING_COLUMNS).issubset(ratings)):
        raise ValueError('Complete unique schemas and nonempty queries required')
    if not np.isfinite(max_age_days) or max_age_days <= 0:
        raise ValueError('Positive finite maximum rating age required')
    q, r = queries[QUERY_COLUMNS].copy(), ratings[RATING_COLUMNS].copy()
    identifiers(q, ['match_id', 'player_a_id', 'player_b_id'])
    identifiers(r, ['player_id', 'utr_player_id', 'source_id'])
    if q.match_id.duplicated().any() or q.player_a_id.eq(q.player_b_id).any():
        raise ValueError('Unique matches and distinct A/B identities required')
    if not q.season.isin([2021, 2022, 2023]).all():
        raise ValueError('Only development seasons 2021–2023 are enabled')
    q['cutoff'] = utc(q.prediction_time_utc)
    if q.cutoff.dt.year.gt(2023).any():
        raise ValueError('Final-test cutoffs are closed')
    if not r.rating_type.eq('verified_singles').all():
        raise ValueError('Use official verified singles UTR consistently')
    r['effective'] = utc(r.rating_time_utc)
    r['published'] = utc(r.published_time_utc)
    if r.effective.gt(r.published).any():
        raise ValueError('A rating cannot be published before its effective date')
    r['rating'] = pd.to_numeric(r.rating, errors='raise')
    if not np.isfinite(r.rating).all() or r.rating.le(0).any():
        raise ValueError('UTR ratings must be finite and positive')
    for left, right in [('player_id', 'utr_player_id'), ('utr_player_id', 'player_id')]:
        if r.groupby(left)[right].nunique().gt(1).any():
            raise ValueError('ATP/UTR player mapping must be one-to-one')
    keys = ['player_id', 'effective', 'published']
    if r.groupby(keys).rating.nunique().gt(1).any():
        raise ValueError('Conflicting UTR values for the same snapshot')
    r = r.sort_values(['effective', 'published', 'source_id']).drop_duplicates(keys)
    groups = {key: rows for key, rows in r.groupby('player_id')}
    selected, features = [], []
    for row in q.itertuples(index=False):
        values, ages, available = [], [], []
        for side in ('a', 'b'):
            player = getattr(row, f'player_{side}_id')
            candidates = groups.get(player)
            chosen = None
            if candidates is not None:
                valid = candidates.loc[
                    candidates.published.le(row.cutoff)
                    & candidates.effective.ge(row.cutoff-pd.Timedelta(days=max_age_days))]
                if not valid.empty:
                    chosen = valid.iloc[-1]
            available.append(chosen is not None)
            values.append(float(chosen.rating) if chosen is not None else 0.)
            ages.append(float((row.cutoff-chosen.effective)/pd.Timedelta(days=1))
                        if chosen is not None else 0.)
            selected.append(dict(match_id=row.match_id, side=side, player_id=player,
                                 available=int(chosen is not None),
                                 rating=values[-1] if chosen is not None else None,
                                 rating_time_utc=str(chosen.effective) if chosen is not None else None,
                                 published_time_utc=str(chosen.published) if chosen is not None else None,
                                 source_id=chosen.source_id if chosen is not None else None))
        both = all(available)
        features.append(dict(utr_diff=values[0]-values[1] if both else 0.,
                             utr_available=int(both), utr_a_available=int(available[0]),
                             utr_b_available=int(available[1]),
                             utr_age_days_a=ages[0], utr_age_days_b=ages[1]))
    result = pd.DataFrame(features, index=queries.index)
    audit = dict(targets=len(q), source_rows=len(ratings), both_players=int(result.utr_available.sum()),
                 one_player=int((result.utr_a_available+result.utr_b_available).eq(1).sum()),
                 neither_player=int((result.utr_a_available+result.utr_b_available).eq(0).sum()),
                 max_age_days=max_age_days, final_test_evaluated=False)
    return result, pd.DataFrame(selected), audit


def model_arrays(base, features, market_available):
    base = np.asarray(base, dtype=float)
    market = np.asarray(market_available)
    if (base.shape != (len(features),) or market.shape != base.shape
            or not np.isfinite(base).all() or not ((base > 0) & (base < 1)).all()
            or not np.isin(market, [0, 1]).all()
            or not {'utr_diff', 'utr_available'}.issubset(features)
            or not features.utr_available.isin([0, 1]).all()):
        raise ValueError('Aligned valid probabilities, UTR features and availability required')
    x = features.utr_diff.to_numpy(float)
    if not np.isfinite(x).all() or np.any(x[features.utr_available.eq(0)] != 0):
        raise ValueError('Finite differences, zero placeholders for missing UTR required')
    return base, x, features.utr_available.eq(1).to_numpy() & market.astype(bool)


class UTRCorrection:
    """logit(p) = logit(opening odds) + beta * historical UTR difference.

    No intercept or learned odds coefficient. Fixed L2 penalty on mean loss;
    missing UTR or missing market price returns the input probability exactly.
    """
    def __init__(self, *, l2=.01):
        if not np.isfinite(l2) or l2 <= 0:
            raise ValueError('Positive fixed L2 penalty required')
        self.l2 = float(l2)

    def fit(self, base, features, market_available, outcomes):
        base, x, mask = model_arrays(base, features, market_available)
        y = np.asarray(outcomes)
        if y.shape != base.shape or not np.isin(y, [0, 1]).all():
            raise ValueError('Aligned binary training outcomes required')
        if mask.sum() < 20 or len(np.unique(y[mask])) != 2 or not np.any(x[mask] != 0):
            raise ValueError('Need >=20 usable training rows, both outcomes and nonzero UTR differences')
        z, x, y = logit(base[mask]), x[mask], y[mask]

        def objective(beta):
            eta = z+beta*x
            return np.mean(np.logaddexp(0., eta)-y*eta)+.5*self.l2*beta**2

        # Penalty bounds the optimum since objective(beta*) <= objective(0).
        bound = float(np.sqrt(2*objective(0.)/self.l2)+1)
        fitted = minimize_scalar(objective, bounds=(-bound, bound), method='bounded',
                                 options={'xatol': 1e-10})
        if not fitted.success or not np.isfinite(fitted.x):
            raise ValueError('UTR coefficient optimization failed')
        self.beta = float(fitted.x)
        self.training_rows = int(mask.sum())
        return self

    def predict_proba(self, base, features, market_available):
        if not hasattr(self, 'beta'):
            raise ValueError('UTR correction has not been fitted')
        base, x, mask = model_arrays(base, features, market_available)
        result = base.copy()
        result[mask] = np.clip(expit(logit(base[mask])+self.beta*x[mask]), 1e-8, 1-1e-8)
        return result

    def to_dict(self):
        return dict(l2=self.l2, beta=self.beta, training_rows=self.training_rows,
                    formula='logit(opening_probability) + beta * utr_diff')

    @classmethod
    def from_dict(cls, data):
        obj = cls(l2=data['l2'])
        if not np.isfinite(data['beta']) or data['training_rows'] < 20:
            raise ValueError('Invalid saved UTR model')
        obj.beta, obj.training_rows = float(data['beta']), int(data['training_rows'])
        return obj
