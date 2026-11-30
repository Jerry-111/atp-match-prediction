"""Audit within-event consistency of the authorized, canonical pre-match attributes."""
import csv
import json
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

root=Path.cwd()
sys.path.insert(0,str(root))
from scripts.model_event_metadata import EVENT_METADATA, corrected_tour_row
from scripts.serve_features import development_entries, _annual_rows
from scripts.baseline import DEFAULT_CACHE

with open('data/processed/mens_singles_2006_2025.csv',newline='') as stream:
    keys={r['match_id'] for r in csv.DictReader(stream) if r['source']=='tour' and r['season'] in {'2024','2025'}}
observations, dates=defaultdict(set),defaultdict(set)
masked=Counter()
for _, raw in _annual_rows(DEFAULT_CACHE,[e for e in development_entries(last_season=2025) if e['season']>=2024]):
    if f"tour:{raw['tourney_id']}:{int(raw['match_num'])}" not in keys:
        continue
    raw=corrected_tour_row(raw)
    event=raw['tourney_id']
    dates[event].add(raw['tourney_date'])
    if event in EVENT_METADATA:
        masked[event]+=1
    for side in ('winner','loser'):
        for field in ('rank','age','rank_points'):
            if event in EVENT_METADATA and field in ('age','rank_points'):
                continue
            observations[event,raw[side+'_id'],field].add(raw[side+'_'+field])
variation=Counter()
max_age_span=Decimal(0)
for (event,player,field),values in observations.items():
    if len(values)>1:
        variation[event,field]+=1
        assert field=='age' and all(values),(event,player,field,values)
        numbers=[Decimal(x) for x in values]
        span=max(numbers)-min(numbers)
        half_unit=max(Decimal(10)**n.as_tuple().exponent for n in numbers)/2
        assert span<=half_unit,(event,player,values)
        max_age_span=max(span,max_age_span)
assert all(len(x)==1 for x in dates.values())
print(json.dumps(dict(events=len(dates),masked_events=dict(masked),
        rounding_variants={str(k):v for k,v in variation.items()},
        max_age_span_years=str(max_age_span)),indent=2))
