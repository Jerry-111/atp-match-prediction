"""Past-only completed-set source qualification and descriptive coverage, no fit."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from scripts.advanced_features import _date
from scripts.baseline import DEFAULT_CACHE
from scripts.model_event_metadata import corrected_tour_row
from scripts.multilevel_features import _season_date
from scripts.paper_margin_features import score_weights
from scripts.serve_features import _annual_rows, development_entries

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/round15'
SALT='158'
WINDOW_DAYS=1460
QUERY_COLUMNS=('match_id','season','tourney_date','player_a_id','player_b_id')
INVENTORY_COLUMNS=('source','season','match_id','tourney_id','tourney_date','round','surface','player_a_id','player_b_id','a_won')
SET_RE=re.compile(r'(\d+)-(\d+)(?:\((\d+)\))?')
NUMERIC=('best_of','n_sets','parsed','sets_won','match_won','prev_win','prev_loss',
         'actual_ww','actual_lw','expected_ww','expected_lw','pseudo_ww','pseudo_lw',
         'variable_prefix','pseudo_changed')
RECORD_COLUMNS=('date','source_id','surface','player_id','opponent_id',*NUMERIC,
                'set_sequence','pseudo_set_sequence','games_json','pseudo_games_json',
                'terminal_games_json','prefix_permutation_json','parse_error')


def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def query_metadata(targets):
    if (not isinstance(targets,pd.DataFrame) or targets.empty or 'a_won' in targets or
        targets.columns.duplicated().any() or not targets.index.is_unique or not set(QUERY_COLUMNS).issubset(targets)):
        raise ValueError('Nonempty label-free uniquely indexed query metadata required')
    q=targets.loc[:,QUERY_COLUMNS].copy()
    if q.match_id.isna().any() or q.match_id.duplicated().any():raise ValueError('Target match identity')
    dates=[]
    for r in q.to_dict('records'):
        numeric_season=float(r['season'])
        if not np.isfinite(numeric_season) or numeric_season!=int(numeric_season):raise ValueError('Integer target season required')
        season=int(numeric_season)
        stamp=pd.to_datetime(str(r['tourney_date']),format='%Y%m%d') if re.fullmatch(r'\d{8}',str(r['tourney_date'])) else pd.Timestamp(r['tourney_date'])
        if pd.isna(stamp) or stamp.tzinfo is not None or stamp!=stamp.normalize():raise ValueError('Whole nominal target date required')
        if season not in range(2009,2024):raise ValueError('Development query seasons2009..2023 only')
        d=_date(r['tourney_date']);_season_date(d,season)
        for key in ('player_a_id','player_b_id'):
            if pd.isna(r[key]) or str(r[key]).strip() in ('','nan','None'):raise ValueError('Missing target player')
        if str(r['player_a_id'])==str(r['player_b_id']):raise ValueError('Self match')
        dates.append(d)
    q['date']=dates;q['cutoff']=[d-timedelta(days=21) for d in dates]
    return q


def eligible_inventory(inventory,maximum):
    # Filter source/year/date metadata BEFORE touching even historical labels.
    if not set(INVENTORY_COLUMNS).issubset(inventory):raise ValueError('Inventory schema')
    mask=inventory.source.eq('tour') & pd.to_numeric(inventory.season,errors='coerce').isin(range(2006,2024))
    indices=[]
    for idx,r in inventory.loc[mask,['season','tourney_date']].iterrows():
        d=_date(r.tourney_date);_season_date(d,int(r.season))
        if d<=maximum:indices.append(idx)
    selected=inventory.loc[indices,list(INVENTORY_COLUMNS)].copy()
    if not selected.index.is_unique or selected.match_id.duplicated().any():raise ValueError('Repeated eligible inventory identity')
    return selected


def read_inventory(path,maximum):
    meta=pd.read_csv(path,usecols=['source','season','tourney_date'])
    keep=np.zeros(len(meta),dtype=bool)
    for i,r in meta.loc[meta.source.eq('tour') & meta.season.between(2006,2023)].iterrows():
        d=_date(r.tourney_date);_season_date(d,int(r.season));keep[i]=d<=maximum
    return pd.read_csv(path,usecols=list(INVENTORY_COLUMNS),keep_default_na=False,
                       skiprows=lambda n:n>0 and not keep[n-1])


def parse_complete_sets(score,best_of):
    """Winner-perspective complete ordinary BO3/5 sets; annotations only on TB scores."""
    try:bo=int(best_of)
    except (TypeError,ValueError):raise ValueError('unsupported_best_of') from None
    if bo not in (3,5) or str(best_of).strip() not in ('3','5','3.0','5.0'):
        raise ValueError('unsupported_best_of')
    tokens=str(score).strip().split()
    groups=[SET_RE.fullmatch(token) for token in tokens]
    if not tokens or any(x is None for x in groups):raise ValueError('unsupported_score_syntax')
    games=[]
    for item in groups:
        a,b,annotation=item.groups();a,b=int(a),int(b)
        if annotation is not None and tuple(sorted((a,b))) not in ((6,7),(12,13)):
            raise ValueError('annotation_on_non_tiebreak_score')
        games.append((a,b))
    try:score_weights(score,bo)
    except (TypeError,ValueError):raise ValueError('unsupported_or_incomplete_score') from None
    sequence=tuple(int(a>b) for a,b in games)
    if sequence[-1]!=1:raise ValueError('winner_did_not_win_terminal_set')
    return bo,tuple(games),sequence


def prefix_permutation(source_id,length):
    if length<2:raise ValueError('Completed match needs at least two sets')
    k=length-1
    return tuple(sorted(range(k),key=lambda i:hashlib.sha256(f'set-order-v1|{SALT}|{source_id}|{i}'.encode()).digest()))


def transition_counts(sequence):
    sequence=tuple(sequence)
    if len(sequence)<2 or any(x not in (0,1) for x in sequence):raise ValueError('Binary set sequence required')
    prefix=sequence[:-1];r=sum(prefix);s=len(prefix)-r;t=sequence[-1];k=len(prefix)
    ww=sum(a==1 and b==1 for a,b in zip(sequence,sequence[1:]))
    lw=sum(a==0 and b==1 for a,b in zip(sequence,sequence[1:]))
    return dict(prev_win=r,prev_loss=s,actual_ww=ww,actual_lw=lw,
                expected_ww=r*(r-1+t)/k,expected_lw=s*(r+t)/k)


def _paired_records(date,key,surface,winner,loser,bo,games,sequence,error=''):
    rows=[];parsed=not error
    permutation=prefix_permutation(key,len(sequence)) if parsed else ()
    for player,opponent,won in ((winner,loser,1),(loser,winner,0)):
        if parsed:
            seq=sequence if won else tuple(1-x for x in sequence)
            own_games=games if won else tuple((b,a) for a,b in games)
            pseudo=tuple(seq[i] for i in permutation)+(seq[-1],)
            pgames=tuple(own_games[i] for i in permutation)+(own_games[-1],)
            if sorted(pgames)!=sorted(own_games) or pgames[-1]!=own_games[-1]:raise AssertionError('Pseudo changed unordered score/terminal')
            counts=transition_counts(seq);pc=transition_counts(pseudo)
            variable=len(set(seq[:-1]))>1
            values=dict(best_of=bo,n_sets=len(seq),parsed=1,sets_won=sum(seq),match_won=won,
                        **counts,pseudo_ww=pc['actual_ww'],pseudo_lw=pc['actual_lw'],
                        variable_prefix=int(variable),pseudo_changed=int(seq!=pseudo))
        else:
            seq=();pseudo=();own_games=();pgames=()
            values=dict.fromkeys(NUMERIC,0);values.update(best_of=bo,match_won=won)
        rows.append(dict(date=date.isoformat(),source_id=key,surface=surface,player_id=player,
                         opponent_id=opponent,**values,set_sequence=''.join('W' if x else 'L' for x in seq),
                         pseudo_set_sequence=''.join('W' if x else 'L' for x in pseudo),
                         games_json=json.dumps(own_games),pseudo_games_json=json.dumps(pgames),
                         terminal_games_json=json.dumps(own_games[-1] if own_games else []),
                         prefix_permutation_json=json.dumps(permutation),parse_error=error))
    return rows


def load_set_order_history(targets,inventory,*,cache_dir=DEFAULT_CACHE,raw_rows=None):
    queries=query_metadata(targets);maximum=max(queries.cutoff)
    selected=eligible_inventory(inventory,maximum)
    expected={str(r['match_id']):r for r in selected.to_dict('records')}
    entries=development_entries() if raw_rows is None else []
    raw_source=_annual_rows(cache_dir,entries) if raw_rows is None else raw_rows
    records=[];seen=set();errors=[];categories=Counter();years=Counter()
    for season,raw in raw_source:
        if int(season) not in range(2006,2024):continue
        # Do not read scores, winner/loser or technical fields for excluded IDs.
        key=f"tour:{raw['tourney_id']}:{int(raw['match_num'])}"
        if key not in expected:continue
        if key in seen:raise ValueError('Repeated eligible raw source ID')
        seen.add(key);row=expected[key];raw=corrected_tour_row(raw)
        a,b=str(row['player_a_id']),str(row['player_b_id']);won=float(row['a_won'])
        winner,loser=str(raw['winner_id']),str(raw['loser_id']);date=_date(row['tourney_date'])
        if (a==b or won not in (0,1) or winner!=(a if won else b) or loser!=(b if won else a)
            or int(row['season'])!=int(season) or _date(raw['tourney_date'])!=date
            or str(raw['surface'])!=str(row['surface']) or str(raw['round'])!=str(row['round'])):
            raise ValueError(f'Historical source identity/date/surface/round/winner mismatch: {key}')
        try:
            bo,games,sequence=parse_complete_sets(raw['score'],raw['best_of']);error=''
            categories[f'BO{bo}_{len(sequence)}sets']+=1
        except (TypeError,KeyError,ValueError) as exc:
            error=str(exc);games=();sequence=();bo=0
            errors.append({'source_id':key,'reason':error});categories['unparsed']+=1
        records.extend(_paired_records(date,key,str(row['surface']),winner,loser,bo,games,sequence,error))
        years[str(int(season))]+=1
    if set(expected)-seen:raise ValueError('Eligible raw score source missing: '+str(sorted(set(expected)-seen)[:3]))
    history=pd.DataFrame(records,columns=RECORD_COLUMNS).sort_values(['date','source_id','player_id']).reset_index(drop=True)
    audit=dict(source_only=True,models_fitted=0,predictions_scored=0,final_2024_2025_raw_opened=False,
               maximum_history_cutoff=maximum.isoformat(),target_rows=len(queries),eligible_history_matches=len(expected),
               parsed_history_matches=int(history.parsed.sum()//2),unparsed_history_matches=len(errors),
               history_player_rows=len(history),format_length_counts=dict(categories),history_matches_by_season=dict(years),
               variable_prefix_matches=int(history.variable_prefix.sum()//2),pseudo_changed_matches=int(history.pseudo_changed.sum()//2),
               parse_failures=errors,source_files=entries,pseudo_policy='SHA256(set-order-v1|158|source_id|prefix_position), sort hashes; keep terminal; same positions for both sides',
               source_code_sha256=sha256(__file__),injected_raw_rows=raw_rows is not None)
    history.attrs.update(audit)
    return history,audit


def source_coverage(targets,history):
    queries=query_metadata(targets);groups={}
    measures=('parsed','unparsed','variable_prefix','pseudo_changed','bo5_five','prev_win','prev_loss')
    for player,group in history.groupby('player_id',sort=False):
        group=group.sort_values(['date','source_id']);dates=[_date(x) for x in group.date]
        matrix=np.column_stack([group.parsed,1-group.parsed,group.variable_prefix,group.pseudo_changed,
                                (group.best_of.eq(5)&group.n_sets.eq(5)).astype(int),group.prev_win,group.prev_loss])
        groups[str(player)]=(dates,np.vstack([np.zeros(len(measures)),np.cumsum(matrix,axis=0)]))
    rows=[]
    for q in queries.to_dict('records'):
        result={'match_id':q['match_id'],'cutoff':q['cutoff'].isoformat()}
        low=q['cutoff']-timedelta(days=WINDOW_DAYS)
        for side in ('a','b'):
            dates,cumulative=groups.get(str(q[f'player_{side}_id']),([],np.zeros((1,len(measures)))))
            i,j=bisect_left(dates,low),bisect_right(dates,q['cutoff'])
            result.update({f'{name}_{side}':int(v) for name,v in zip(measures,cumulative[j]-cumulative[i])})
        rows.append(result)
    return pd.DataFrame(rows,index=targets.index)


def main(output=OUT):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    target_path=ROOT/'results/round3/development_targets.csv';inventory_path=ROOT/'data/processed/mens_singles_2006_2025.csv'
    targets=pd.read_csv(target_path,usecols=list(QUERY_COLUMNS),dtype={'player_a_id':str,'player_b_id':str})
    inventory=read_inventory(inventory_path,max(query_metadata(targets).cutoff))
    records,audit=load_set_order_history(targets,inventory)
    recpath=output/'source_records.csv.gz';covpath=output/'target_coverage.csv'
    records.to_csv(recpath,index=False,compression={'method':'gzip','mtime':0})
    coverage=source_coverage(targets,records);coverage.to_csv(covpath,index=False)
    manifest={'source_only':True,'source_files':audit['source_files'],'input_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in (target_path,inventory_path)},
              'maximum_history_cutoff':audit['maximum_history_cutoff'],'source_code_sha256':sha256(__file__),
              'final_2024_2025_raw_opened':False,'models_fitted':0}
    (output/'source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    by_year={}
    for year in sorted(targets.season.unique()):
        part=coverage.loc[targets.season.eq(year)]
        by_year[str(year)]={'targets':len(part),'both_parsed_history':int((part.parsed_a.gt(0)&part.parsed_b.gt(0)).sum()),
                           'either_parsed_history':int((part.parsed_a.gt(0)|part.parsed_b.gt(0)).sum()),
                           'both_variable_prefix_history':int((part.variable_prefix_a.gt(0)&part.variable_prefix_b.gt(0)).sum()),
                           'both_five_set_history':int((part.bo5_five_a.gt(0)&part.bo5_five_b.gt(0)).sum())}
    audit.update(coverage_by_year=by_year,artifact_sha256={str(p.relative_to(ROOT)):sha256(p) for p in (recpath,covpath,output/'source_manifest.json')})
    (output/'source_qualification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if k not in ('source_files','parse_failures')},indent=2))
    return audit


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=OUT)
    main(parser.parse_args().output)
