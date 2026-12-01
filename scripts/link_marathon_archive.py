"""Outcome-blind linkage of cached 2021–23 archived prematch Marathon prices.

No quote timestamps are manufactured. This output is NOT opening-price data.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import pandas as pd
from scripts.market_data import normalize_name, REVIEWED_NAMES, de_vig

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'data/raw/multibook_identity_20261130'
OUT = ROOT/'reviews/multibook_archive_20261130'
TARGET_COLUMNS = ['match_id','season','tourney_date','tourney_id','round','surface',
                  'player_a_id','player_b_id','player_a_name','player_b_name']
EARLY = {'R128':0,'R64':1,'R32':2,'R16':3}
LATE = {'QF':9,'SF':10,'F':12}
SURFACE = {1:'Hard',2:'Clay',3:'Hard',5:'Grass'}


def load_cache(directory=CACHE):
    directory = Path(directory)
    ledger = json.loads((directory/'requests.json').read_text())
    pages = defaultdict(dict)
    manifests = []
    for entry in ledger:
        parts = urlsplit(entry['path']); q = parse_qs(parts.query)
        if q.get('filter') != ['PlayerGroup:singles;TourRank:2,3,4']:
            continue
        year = int(parts.path.split('/')[-2][:4])
        if year not in (2021,2022,2023):
            raise ValueError('Final holdout closed')
        file = directory/entry['file']
        if hashlib.sha256(file.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Source hash mismatch')
        data = json.loads(file.read_text()); page = int(q['pageNo'][0])
        if page in pages[year] or data['pageNo'] != page:
            raise ValueError('Duplicate or mismatched page')
        pages[year][page] = data
        manifests.append({k:entry[k] for k in ('path','file','sha256')})
    rows = []
    for year in (2021,2022,2023):
        group = pages[year]
        if not group or sorted(group) != list(range(1,max(group)+1)):
            raise ValueError('Incomplete annual pagination')
        for page, data in sorted(group.items()):
            if data['hasNextPage'] != (page < max(group)):
                raise ValueError('Missing terminal page')
            for r in data['data']:
                event = r['tournament']
                if event['rankId'] not in (2,3,4) or int(r['date'][:4]) != year:
                    raise ValueError('Season or level filter mismatch')
                ids = [int(r['player1Id']),int(r['player2Id'])]
                key = list(map(int,r['matchKey'].split('-')))
                if key != [*ids,int(r['tournamentId']),int(r['roundId'])]:
                    raise ValueError('Stable identity key mismatch')
                rows.append(dict(season=year,source_match_key=r['matchKey'],
                    source_event_id=r['tournamentId'],source_round=r['roundId'],
                    source_date=r['date'][:10],source_event_date=event['date'][:10],
                    source_event_name=event['name'],surface=SURFACE.get(event['courtId']),
                    source_id1=ids[0],source_id2=ids[1],name1=r['player1']['name'],
                    name2=r['player2']['name'],odds1=r.get('odd1'),odds2=r.get('odd2')))
    frame = pd.DataFrame(rows)
    if frame.source_match_key.duplicated().any():
        raise ValueError('Duplicate source match keys')
    return frame, manifests


def link(targets, source):
    """Use unique names, event anchors, court and round; never outcomes/prices."""
    if targets.match_id.duplicated().any() or not targets.season.isin((2021,2022,2023)).all():
        raise ValueError('Unique development targets required')
    aliases = defaultdict(set)
    for r in targets.itertuples():
        for side in ('a','b'):
            aliases[normalize_name(getattr(r,f'player_{side}_name'))].add(getattr(r,f'player_{side}_id'))
    for pid, (name, alias, _) in REVIEWED_NAMES.items():
        if aliases.get(normalize_name(name)) == {pid}:
            aliases[normalize_name(alias)].add(pid)
    ids = defaultdict(set)
    for r in source.itertuples():
        for side in (1,2):
            candidates = aliases.get(normalize_name(getattr(r,f'name{side}')),set())
            if len(candidates)==1:
                ids[getattr(r,f'source_id{side}')].update(candidates)
    inverse = defaultdict(set)
    for sid, pids in ids.items():
        if len(pids)==1:
            inverse[next(iter(pids))].add(sid)
    mapping = {sid:next(iter(ps)) for sid,ps in ids.items()
               if len(ps)==1 and len(inverse[next(iter(ps))])==1}
    source = source.copy()
    source['id1'] = source.source_id1.map(mapping)
    source['id2'] = source.source_id2.map(mapping)
    index = defaultdict(list)
    for r in source.itertuples():
        if pd.notna(r.id1) and pd.notna(r.id2) and r.source_round in {*range(4,8),9,10,12}:
            index[(r.season,tuple(sorted((r.id1,r.id2))))].append(r)
    candidates = {}; anchors = defaultdict(set); offsets = defaultdict(set)
    for t in targets.itertuples():
        found = []
        for s in index[(t.season,tuple(sorted((t.player_a_id,t.player_b_id))))]:
            dt = (pd.Timestamp(s.source_event_date)-pd.Timestamp(t.tourney_date)).days
            day = (pd.Timestamp(s.source_date)-pd.Timestamp(t.tourney_date)).days
            if s.surface != t.surface or abs(dt)>3 or not -3<=day<=20:
                continue
            if t.round in LATE and s.source_round != LATE[t.round]:
                continue
            if t.round in EARLY and s.source_round not in range(4,8):
                continue
            if t.round not in {*EARLY,*LATE}:
                continue
            found.append(s)
        candidates[t.match_id] = found
        if len(found)==1:
            s=found[0]; event=(t.tourney_id,s.source_event_id)
            anchors[event].add(t.match_id)
            if t.round in EARLY:
                offsets[event].add(s.source_round-EARLY[t.round])
    eligible = {event for event, a in anchors.items() if len(a)>=3 and len(offsets[event])<=1}
    forward = Counter(a for a,b in eligible); reverse = Counter(b for a,b in eligible)
    events = {a:b for a,b in eligible if forward[a]==1 and reverse[b]==1}
    out=[]
    for t in targets.itertuples():
        row={'match_id':t.match_id,'season':t.season,'status':'no_verified_match',
             'source_match_key':None,'marathon_available':False,'marathon_logit_diff':0.}
        found=[s for s in candidates[t.match_id] if events.get(t.tourney_id)==s.source_event_id
               and (t.round not in EARLY or s.source_round-EARLY[t.round] in offsets[(t.tourney_id,s.source_event_id)])]
        if len(found)==1:
            s=found[0]; a_first=s.id1==t.player_a_id
            oa,ob=(s.odds1,s.odds2) if a_first else (s.odds2,s.odds1)
            z,over,available=de_vig(oa,ob)
            row.update(status='linked',source_match_key=s.source_match_key,
                source_event_id=s.source_event_id,source_date=s.source_date,
                source_a_id=s.source_id1 if a_first else s.source_id2,
                source_b_id=s.source_id2 if a_first else s.source_id1,
                marathon_odds_a=oa,marathon_odds_b=ob,marathon_logit_diff=z,
                marathon_available=bool(available),marathon_overround=over,
                event_anchor_count=len(anchors[(t.tourney_id,s.source_event_id)]))
        out.append(row)
    linked = pd.DataFrame(out)
    if linked.loc[linked.status.eq('linked'),'source_match_key'].duplicated().any():
        raise ValueError('One source match cannot serve multiple targets')
    audit = dict(source_rows=len(source),canonical_players=len(mapping),verified_events=len(events),
        unmatched_names=sorted({getattr(r,f'name{side}') for r in source.itertuples() for side in (1,2)
                               if pd.isna(getattr(r,f'id{side}'))}))
    return linked,audit


def main():
    targets=pd.read_csv(ROOT/'results/round3/development_targets.csv',usecols=TARGET_COLUMNS)
    targets=targets[targets.season.isin((2021,2022,2023))].copy()
    assert targets.groupby('season').size().to_dict()=={2021:2388,2022:2528,2023:2588}
    source,manifest=load_cache(); linked,audit=link(targets,source)
    OUT.mkdir(parents=True,exist_ok=True)
    linked.to_csv(OUT/'linked_matches.csv',index=False)
    audit.update(source_files=manifest,information_condition='Archived Marathonbet prematch; quote time unknown; NOT opening or synchronized.',
        coverage=[dict(season=int(y),targets=len(g),linked=int(g.status.eq('linked').sum()),
                       available=int(g.marathon_available.sum())) for y,g in linked.groupby('season')])
    (OUT/'linkage_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if k not in ('source_files','unmatched_names')},indent=2))


if __name__=='__main__':
    main()
