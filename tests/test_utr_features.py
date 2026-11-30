"""Temporal leakage, identity, symmetry and import checks for historical UTR."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.utr_features import (
    RATING_COLUMNS, UTRCorrection, historical_features, load_ratings,
)
from scripts.check_utr import evaluate


def queries():
    return pd.DataFrame([
        dict(match_id='m1', season=2023, player_a_id='a', player_b_id='b',
             prediction_time_utc='2023-01-10T00:00:00Z'),
        dict(match_id='m2', season=2023, player_a_id='a', player_b_id='c',
             prediction_time_utc='2023-01-10T00:00:00Z')], index=[8, 3])


def ratings():
    def row(player, rating, effective, published=None):
        return dict(player_id=player, utr_player_id='utr_'+player,
                    rating=rating, rating_time_utc=effective,
                    published_time_utc=published or effective,
                    rating_type='verified_singles', source_id='fixture')
    return pd.DataFrame([
        row('a', 12., '2023-01-01T00:00:00Z'),
        row('b', 10., '2023-01-10T00:00:00Z'),
        # Backdated revision first published after our cutoff must not leak.
        row('a', 15., '2023-01-01T00:00:00Z', '2023-01-11T00:00:00Z'),
        row('a', 16., '2023-02-01T00:00:00Z'),
    ])


class HistoricalUTRTests(unittest.TestCase):
    def test_cutoff_revision_and_missing(self):
        x, selected, audit = historical_features(queries(), ratings())
        self.assertEqual(x.index.tolist(), [8, 3])
        self.assertEqual(x.utr_diff.tolist(), [2., 0.])
        self.assertEqual(x.utr_available.tolist(), [1, 0])
        self.assertEqual(audit['both_players'], 1)
        self.assertEqual(audit['one_player'], 1)
        self.assertEqual(selected.query('side == "a"').rating.tolist(), [12., 12.])

    def test_future_value_poisoning_and_row_order(self):
        first = historical_features(queries(), ratings())[0]
        altered = ratings()
        altered.loc[2:, 'rating'] = 100.
        second = historical_features(queries(), altered.iloc[::-1])[0]
        pd.testing.assert_frame_equal(first, second)
        reordered = historical_features(queries().iloc[::-1], ratings())[0]
        pd.testing.assert_frame_equal(first, reordered.loc[first.index])

    def test_exchange_players_and_age(self):
        q = queries()
        x = historical_features(q, ratings())[0]
        q[['player_a_id', 'player_b_id']] = q[['player_b_id', 'player_a_id']].to_numpy()
        mirrored = historical_features(q, ratings())[0]
        np.testing.assert_array_equal(x.utr_diff, -mirrored.utr_diff)
        np.testing.assert_array_equal(x.utr_a_available, mirrored.utr_b_available)
        np.testing.assert_array_equal(x.utr_age_days_a, mirrored.utr_age_days_b)

    def test_expired_ratings_and_empty_source(self):
        x, _, _ = historical_features(queries(), ratings(), max_age_days=5)
        self.assertEqual(x.utr_available.sum(), 0)
        x, _, audit = historical_features(queries(), pd.DataFrame(columns=RATING_COLUMNS))
        self.assertEqual(len(x), 2)
        self.assertEqual(audit['neither_player'], 2)

    def test_conflicting_identity_value_and_type(self):
        cases = []
        bad = ratings(); bad.loc[2, 'utr_player_id'] = 'wrong'; cases.append(bad)
        bad = ratings(); bad.loc[1, 'utr_player_id'] = 'utr_a'; cases.append(bad)
        bad = pd.concat([ratings(), ratings().iloc[[0]].assign(rating=13.)]); cases.append(bad)
        bad = ratings(); bad.loc[0, 'rating_type'] = 'unverified_singles'; cases.append(bad)
        bad = ratings(); bad.loc[0, 'rating'] = np.nan; cases.append(bad)
        for bad in cases:
            with self.subTest(data=bad.to_dict()), self.assertRaises(ValueError):
                historical_features(queries(), bad)

    def test_invalid_dates_holdout_and_duplicate_matches(self):
        bad = ratings(); bad.loc[0, 'published_time_utc'] = '2022-12-31T00:00:00Z'
        with self.assertRaises(ValueError): historical_features(queries(), bad)
        bad = ratings(); bad.loc[0, 'rating_time_utc'] = '2023-01-01'
        with self.assertRaises(ValueError): historical_features(queries(), bad)
        badq = queries(); badq.loc[8, 'season'] = 2024
        with self.assertRaises(ValueError): historical_features(badq, ratings())
        badq = queries(); badq.loc[8, 'prediction_time_utc'] = '2024-01-01T00:00:00Z'
        with self.assertRaises(ValueError): historical_features(badq, ratings())
        badq = queries(); badq.loc[3, 'match_id'] = 'm1'
        with self.assertRaises(ValueError): historical_features(badq, ratings())

    def test_manifest_hash_and_attestations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv, manifest = root/'ratings.csv', root/'manifest.json'
            ratings().to_csv(csv, index=False)
            meta = dict(schema_version=1, ratings_csv_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
                        historical_as_published=True, identity_mapping_verified=True,
                        permitted_use='Synthetic unit-test fixture only',
                        sources={'fixture': dict(url='https://example.org/fixture',
                                                 availability_evidence='Synthetic fixture')})
            manifest.write_text(json.dumps(meta))
            self.assertEqual(len(load_ratings(csv, manifest)[0]), 4)
            for key in ['historical_as_published', 'identity_mapping_verified']:
                changed = dict(meta, **{key: False})
                manifest.write_text(json.dumps(changed))
                with self.assertRaises(ValueError): load_ratings(csv, manifest)
            manifest.write_text(json.dumps(meta))
            csv.write_text(csv.read_text()+'\n')
            with self.assertRaises(ValueError): load_ratings(csv, manifest)


class UTRCorrectionTests(unittest.TestCase):
    def sample(self):
        x = np.tile([-1., 1.], 25)
        features = pd.DataFrame(dict(utr_diff=x, utr_available=np.ones(50, dtype=int)))
        return np.full(50, .5), features, np.ones(50, dtype=int), (x > 0).astype(int)

    def test_fitted_correction_fallback_and_reload(self):
        p, x, market, y = self.sample()
        model = UTRCorrection().fit(p, x, market, y)
        self.assertGreater(model.beta, 0)
        q = model.predict_proba(p, x, market)
        self.assertTrue(np.all(q[y == 1] > .5))
        missing = x.copy(); missing.loc[0, ['utr_diff', 'utr_available']] = 0
        market[1] = 0
        fallback = model.predict_proba(p, missing, market)
        np.testing.assert_array_equal(fallback[:2], p[:2])
        reloaded = UTRCorrection.from_dict(json.loads(json.dumps(model.to_dict())))
        np.testing.assert_array_equal(fallback, reloaded.predict_proba(p, missing, market))

    def test_symmetry_and_unusable_training_outcomes(self):
        p, x, market, y = self.sample()
        x.loc[:3, ['utr_diff', 'utr_available']] = 0
        model = UTRCorrection().fit(p, x, market, y)
        poisoned = y.copy(); poisoned[:4] = 1-poisoned[:4]
        other = UTRCorrection().fit(p, x, market, poisoned)
        self.assertEqual(model.beta, other.beta)
        swapped = x.copy(); swapped.utr_diff *= -1
        q = model.predict_proba(p, x, market)
        np.testing.assert_allclose(q+model.predict_proba(1-p, swapped, market), 1, atol=1e-15)

    def test_data_readiness_failure(self):
        p, x, market, y = self.sample()
        with self.assertRaises(ValueError): UTRCorrection().fit(p[:10], x.iloc[:10], market[:10], y[:10])
        with self.assertRaises(ValueError): UTRCorrection().fit(p, x, market, np.ones(50))
        x[['utr_diff', 'utr_available']] = 0
        with self.assertRaises(ValueError): UTRCorrection().fit(p, x, market, y)

    def test_synthetic_chronological_runner_and_disk_models(self):
        # Synthetic plumbing test; these are never reported as tennis results.
        n = 30
        seasons = np.repeat([2021, 2022, 2023], n)
        rows = pd.DataFrame(dict(match_id=[f'fixture_{i}' for i in range(3*n)],
                                 season=seasons, a_won=np.tile([0, 1], 3*n//2),
                                 tourney_date=[f'{y}-06-01' for y in seasons]))
        features = pd.DataFrame(dict(utr_diff=np.tile([-1., 1.], 3*n//2), utr_available=1))
        # One evaluation player pair lacks UTR: preserve the exact baseline.
        features.loc[2*n, ['utr_diff', 'utr_available']] = 0
        links = pd.DataFrame(dict(market_match_utc=[f'{y}-06-02T00:00:00Z' for y in seasons]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checks = evaluate(root, rows, features, links, np.full(3*n, .5), np.ones(3*n, bool))
            models = json.loads((root/'models.json').read_text())
            self.assertEqual(models['2022']['model']['training_rows'], n)
            self.assertEqual(models['2023']['model']['training_rows'], 2*n)
            self.assertEqual(len(checks), 2)
            comparison = pd.read_csv(root/'comparison.csv')
            self.assertEqual(len(comparison), 8)
            self.assertTrue(comparison.loc[comparison.scope.eq('all'), 'matches'].eq(n).all())
            predictions = pd.read_csv(root/'predictions.csv')
            absent = predictions.loc[predictions.match_id.eq(f'fixture_{2*n}')].iloc[0]
            self.assertEqual(absent.opening_market_utr, absent.opening_market)


if __name__ == '__main__':
    unittest.main()
