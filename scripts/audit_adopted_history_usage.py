"""Count adopted-model history states using metadata and saved features, no fit."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def audit(source_root):
    source_root=Path(source_root)
    paths={name:source_root/path for name,path in {
        'inventory':'data/processed/mens_singles_2006_2025.csv',
        'registry':'results/round5/search_registry.json',
        'targets':'results/round3/development_targets.csv',
        'history_features':'results/round5/development_features.csv',
        'market_features':'results/round8/market_residual/opening/development_features.csv',
        'links':'results/round5/market/linked_matches.csv'}.items()}
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    registry=json.loads(paths['registry'].read_text())
    assert sha(paths['inventory'])==registry['inventory_sha256']
    # No inventory outcomes are loaded, including the held-out seasons.
    inventory=pd.read_csv(paths['inventory'],usecols=['match_id','source','season','tourney_date'])
    assert len(inventory)==161989 and inventory.match_id.is_unique
    inventory.tourney_date=pd.to_datetime(inventory.tourney_date.astype(str)).dt.strftime('%Y-%m-%d')
    metadata=registry['feature_metadata']['multilevel']
    cutoff=metadata['latest_history_cutoff']
    def scope(day):
        return inventory[inventory.season.between(2006,2023)&inventory.source.isin(('tour','challenger','qualifying'))&inventory.tourney_date.le(day)]
    all_history=scope(cutoff)
    assert all_history.groupby('source').size().to_dict()==metadata['source_history_counts']
    manifest=json.loads((ROOT/'models/adopted_opening_history/manifest.json').read_text())
    targets=pd.read_csv(paths['targets'],usecols=['match_id','season','tourney_date'])
    assert targets.season.le(2023).all()
    targets=targets[targets.season.between(2021,2023)].copy()
    columns=[c for c in manifest['input_columns'] if c.startswith('ml_')]
    features=pd.read_csv(paths['market_features'],usecols=columns+['quote_available']);features.index=targets.index
    links=pd.read_csv(paths['links'],usecols=['match_id','market_match_utc']).set_index('match_id').loc[targets.match_id]
    utc=pd.to_datetime(links.market_match_utc,utc=True).to_numpy()
    boundary=pd.to_datetime(targets.loc[targets.season.eq(2023),'tourney_date']).min()-pd.Timedelta(days=21)
    fit=targets.season.le(2022)&pd.to_datetime(targets.tourney_date).le(boundary)&features.quote_available.eq(1)&(utc<=boundary.tz_localize('UTC'))
    assert int(fit.sum())==manifest['fit_rows']==4854
    training_cutoff=(pd.Timestamp(targets.loc[fit,'tourney_date'].max())-pd.Timedelta(days=21)).date().isoformat()
    train_history=scope(training_cutoff)
    historical=pd.read_csv(paths['history_features'],usecols=columns).loc[targets.index]
    assert np.array_equal(historical.to_numpy(),features[columns].to_numpy())
    model=joblib.load(ROOT/'models/adopted_opening_history/model.joblib')
    indices=[model.spec['columns'].index(c) for c in columns]
    assert len(indices)==27 and np.count_nonzero(model.beta_[indices])==27
    excluded_final=int(inventory.season.ge(2024).sum())
    excluded_late=int(inventory.season.le(2023).sum())-len(all_history)
    assert len(all_history)+excluded_final+excluded_late==len(inventory)
    report=dict(definition='Unique inventory records in cross-level rating states up to the maximum relevant query cutoff; not the number of supervised fitting rows or a per-record marginal-effect attribution.',
        inventory_rows=len(inventory),
        training_history=dict(rows=len(train_history),latest_source_tournament_start=training_cutoff,by_source=train_history.groupby('source').size().to_dict()),
        through_development_history=dict(rows=len(all_history),latest_source_tournament_start=cutoff,by_source=all_history.groupby('source').size().to_dict(),inventory_fraction=len(all_history)/len(inventory)),
        excluded=dict(final_seasons_2024_2025=excluded_final,development_after_last_cutoff=excluded_late),
        correction_fit=dict(rows=int(fit.sum()),by_season=targets[fit].groupby('season').size().to_dict()),
        cross_level_features=dict(count=len(columns),nonzero_coefficients=27,exact_saved_feature_match=True,columns=columns),
        limitations=['Each target queries its own past-only state; maximum-cutoff totals are not available to every earlier target.',
                     'Earlier 2023 outcomes can update later eligible 2023 history; correction coefficients are not refitted on 2023.',
                     'Processing a record into the rating bank does not prove a nonzero marginal effect on an evaluated prediction.'],
        source_sha256={str(p.relative_to(source_root)):sha(p) for p in paths.values()},
        new_fits=0,final_outcomes_read=False)
    out=ROOT/'reviews/adopted_history_usage_20261130';out.mkdir(parents=True,exist_ok=True)
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['inventory_rows','training_history','through_development_history','excluded','correction_fit']},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-root',type=Path,default=ROOT)
    audit(parser.parse_args().source_root)
