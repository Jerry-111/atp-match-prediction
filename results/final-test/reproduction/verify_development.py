"""Re-score 2023 from fitted artifacts, then audit the Cincinnati final."""
import json
import sys
from pathlib import Path
from datetime import date, timedelta
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

root = Path.cwd()
sys.path.insert(0, str(root))
from scripts.metrics import score_probabilities
from scripts.predict_frozen import predict_bundle
from scripts.train_round2 import predict_round2
from scripts.train_round3 import predict_round3
from scripts.train_round4 import predict_round4

checks = {
    1: {'lr_000_C0.1': (1640, .62980), 'lr_101_C0.01': (None, .62891),
        'lr_111_C0.1': (None, .63021), 'raw_elo_k32_diff': (1640, .63915),
        'oof_convex_ensemble': (1684, .61153)},
    4: {'add_age_spline_C0.01': (1696, .609407)},
}
base = pd.read_csv('data/processed/model_features.csv')
validation = base.loc[base.season.eq(2023)].reset_index(drop=True)
assert len(validation) == validation.match_id.nunique() == 2588
detail = {}
with threadpool_limits(limits=4):
    for n, (directory, predict) in enumerate(zip(('modeling', 'round2','round3','round4'),
                        (predict_bundle,predict_round2,predict_round3,predict_round4)), 1):
        folder = Path('results') / directory
        targets = base if n < 3 else pd.read_csv('results/round3/development_targets.csv')
        x = pd.read_csv(folder / 'development_features.csv')
        mask = targets.season.eq(2023)
        pd.testing.assert_frame_equal(targets[mask][['match_id','a_won']].reset_index(drop=True),
                                      validation[['match_id','a_won']])
        assert len(targets) == len(x)
        bundle = joblib.load(folder / 'frozen_models.joblib')
        assert list(x) == list(bundle['feature_names'])
        p = predict(bundle, x[mask]).reset_index(drop=True)
        ref = pd.read_csv(folder/'validation_predictions.csv').set_index('match_id').loc[validation.match_id]
        diff = float(np.max(np.abs(ref[list(p)].to_numpy()-p.to_numpy())))
        assert diff < 1e-10, (n, diff)
        print(f'Round {n}: {len(p)} rows, {p.shape[1]} probability columns, max abs difference {diff:.3g}', flush=True)
        scores = {}
        for name, (correct, loss) in checks.get(n, {}).items():
            result = score_probabilities(zip(validation.match_id, validation.a_won),zip(validation.match_id,p[name]))
            assert (correct is None or result['correct'] == correct) and abs(result['mean_log_loss'] - loss) <= .0001, (name,result)
            scores[name] = result
            print(name, result, flush=True)
        if n == 1:
            subset_scores = {name:score_probabilities(zip(validation.match_id,validation.a_won),zip(validation.match_id,p[name]))['mean_log_loss'] for name in p if name.startswith('lr_')}
            assert len(subset_scores)==8 and min(subset_scores,key=subset_scores.get)=='lr_101_C0.01'
        if n == 4:
            assert bundle['frozen']['recommendation'] == 'add_age_spline_C0.01'
        detail[str(n)] = dict(columns=len(p.columns), max_abs_probability_error=diff, scores=scores)

target = validation.set_index('match_id').loc['2023-422:55']
day = date.fromisoformat(target.tourney_date)
cutoff = day - timedelta(days=21)
history = pd.read_csv('data/processed/mens_singles_2006_2025.csv', dtype={'a_won':'string'})
history = history.loc[history.source.eq('tour') & history.season.between(2006,2023)].copy()
history['day'] = pd.to_datetime(history.tourney_date.astype(str),format='%Y%m%d').dt.date
history = history.loc[history.day.le(cutoff)]
assert history.a_won.isin(['0','1']).all()
history['winner'] = history.player_a_id.where(history.a_won.eq('1'), history.player_b_id)
audit = {}
def audit_history(key, hist, player, wins, played):
    observed = (int(hist.winner.eq(player).sum()),len(hist))
    latest = max(hist.day)
    assert observed == (wins, played) and latest <= cutoff, (key,observed,latest)
    audit[key] = dict(wins=observed[0], matches=observed[1], latest=latest.isoformat())
    print(key,audit[key],flush=True)

for side, s_expected, r_expected in [('a',(22,26),(17,18)),('b',(27,29),(13,14))]:
    player = target['player_'+side+'_id']
    player_history = history[history.player_a_id.eq(player) | history.player_b_id.eq(player)]
    for key, mask, stats, fields in [
        ('surface',player_history.surface.eq(target.surface) & player_history.day.ge(day-timedelta(days=364)),s_expected, 'surface'),
        ('recent',player_history.day.ge(day-timedelta(days=90)),r_expected,'overall')]:
        assert stats == (target[f'{fields}_wins_{side}'],target[f'{fields}_matches_{side}'])
        audit_history(key+'_'+side,player_history[mask],player,*stats)
        if key=='surface':
            assert audit[key+'_'+side]['latest']==target['latest_history_date_'+side]
pair = history[history.player_a_id.eq(target.player_a_id) & history.player_b_id.eq(target.player_b_id)]
assert (target.h2h_wins_a, target.h2h_matches) == (2,3)
audit_history('h2h',pair,target.player_a_id,2,3)
(root.parent/'development_check.json').write_text(json.dumps(dict(rounds=detail,cutoff=cutoff.isoformat(),history=audit),indent=2)+'\n')
