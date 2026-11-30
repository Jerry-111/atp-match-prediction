"""Plan/fetch 18 outcome-blind free-tier historical-odds availability probes.

Fetched name-search records are NOT ready model inputs: stored outcome order
and multiple matches per pair/year require subsequent metadata verification.
No subscription is created. No credentials are accepted on the command line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HOST = 'tennis-api-atp-wta-itf.p.rapidapi.com'
ENDPOINT = '/tennis/v2/extend/api/historical-odds/history'
COLS = ['match_id', 'season', 'surface', 'player_a_name', 'player_b_name', 'tourney_date']


def plan_probes(targets):
    """Two deterministic name-pair probes per year/surface, no labels used."""
    rows = targets[COLS].copy()
    if rows.match_id.duplicated().any() or not rows.season.le(2023).all():
        raise ValueError('Unique development-only targets required')
    rows = rows[rows.season.isin((2021, 2022, 2023))].copy()
    rows['order_hash'] = rows.match_id.map(lambda m: hashlib.sha256(str(m).encode()).hexdigest())
    samples = []
    for year in (2021, 2022, 2023):
        for surface in ('Hard', 'Clay', 'Grass'):
            pool = rows[rows.season.eq(year) & rows.surface.eq(surface)].sort_values('order_hash')
            pool = pool.drop_duplicates(['player_a_name', 'player_b_name']).head(2)
            if len(pool) != 2:
                raise ValueError('Each source-probe stratum needs two target matches')
            for row in pool.itertuples():
                query = dict(year=year, player1=row.player_a_name, player2=row.player_b_name, market_id=1)
                samples.append(dict(match_id=row.match_id, season=year, surface=surface,
                                    tourney_date=row.tourney_date, query=query,
                                    path=ENDPOINT+'?'+urllib.parse.urlencode(query)))
    return samples


def validate_plan(plan):
    if not isinstance(plan, list) or len(plan) != 18:
        raise ValueError('Only the fixed 18-probe plan is supported')
    for item in plan:
        query = item['query']
        if (set(query) != {'year', 'player1', 'player2', 'market_id'}
                or query['year'] not in (2021, 2022, 2023) or query['market_id'] != 1
                or item['season'] != query['year']
                or item['path'] != ENDPOINT+'?'+urllib.parse.urlencode(query)):
            raise ValueError('Unexpected endpoint or final-test query')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('Refusing to forward an API credential to a redirected URL')


def inspect_payload(data):
    """Count availability without assuming one shape or certifying match identity.

    The live API returns market->book for a single result, and
    matchKey->market->book for multiple results. Flat groups without meta retain
    an unresolved identity; the market name must never be called a match key.
    """
    if not isinstance(data, dict) or data.get('success') is not True or not isinstance(data.get('result'), dict):
        raise ValueError('Unexpected historical response; do not interpret as no coverage')
    result = data['result']
    if not result:
        return dict(shape='empty', source_groups=0, source_match_keys=[],
                    quote_counts={}, both_books=False, identity_verified=False)
    if 'Full Time Result' in result:
        groups, shape = [result], 'flat'
        meta = data.get('meta', {})
        keys = [meta['matchKey']] if isinstance(meta, dict) and meta.get('matchKey') else []
    else:
        groups, shape, keys = list(result.values()), 'keyed', list(result)
        if not all(len(key.split('-')) == 4 and all(s.isdigit() for s in key.split('-')) for key in keys):
            raise ValueError('Unrecognized historical response shape')
    counts = {}
    both = False
    for group in groups:
        books = group.get('Full Time Result', {})
        if not isinstance(books, dict) or not all(isinstance(q, list) for q in books.values()):
            raise ValueError('Unexpected bookmaker quote structure')
        for book, quotes in books.items():
            counts[book] = counts.get(book, 0)+len(quotes)
        both |= bool(books.get('Pinnacle')) and bool(books.get('Marathonbet'))
    return dict(shape=shape, source_groups=len(groups), source_match_keys=keys,
                quote_counts=counts, both_books=both, identity_verified=False)


def fetch_probes(plan, output, *, key):
    validate_plan(plan)
    if not key:
        raise ValueError('Set TENNIS_RAPIDAPI_KEY locally; no requests were sent')
    if output.exists():
        raise ValueError('Use a new output directory to preserve prior probes')
    output.mkdir(parents=True)
    opener = urllib.request.build_opener(NoRedirect)
    summary = []
    for number, item in enumerate(plan):
        request = urllib.request.Request('https://'+HOST+item['path'], headers={
            'X-RapidAPI-Key': key, 'X-RapidAPI-Host': HOST, 'Accept': 'application/json'})
        try:
            with opener.open(request, timeout=30) as response:
                data = json.load(response)
        except urllib.error.HTTPError as error:
            # Do not print response bodies or headers that may contain secrets.
            (output/'stopped.json').write_text(json.dumps(dict(http_status=error.code,
                completed=len(summary), failed_probe=number, final_test_evaluated=False))+'\n')
            raise RuntimeError(f'Historical API returned HTTP {error.code}; stopped without retries') from None
        inspection = inspect_payload(data)
        # Store only the documented historical-odds payload, not result labels.
        safe = dict(success=True, result=data['result'])
        if isinstance(data.get('meta'), dict):
            safe['meta'] = {name: data['meta'][name] for name in ('matchKey', 'queryMatchKey')
                            if name in data['meta']}
        raw = json.dumps(safe, ensure_ascii=False, indent=2).encode()
        file = output/f'probe_{number:02d}.json'
        file.write_bytes(raw)
        summary.append(dict(probe=number, match_id=item['match_id'], season=item['season'],
                            surface=item['surface'], **inspection,
                            sha256=hashlib.sha256(raw).hexdigest(), path=item['path']))
        (output/'coverage_probe.json').write_text(json.dumps(dict(probes=summary,
            status='availability_only_not_model_ready', final_test_evaluated=False), indent=2)+'\n')
        print(f'Probe {number+1}/18: {inspection["source_groups"]} source groups; identity/orientation unverified', flush=True)
        if number+1 < len(plan):
            time.sleep(.3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('plan')
    prepare.add_argument('--output', type=Path, required=True)
    fetch = sub.add_parser('fetch')
    fetch.add_argument('--plan', type=Path, required=True)
    fetch.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'plan':
        if args.output.exists():
            raise ValueError('Plan output already exists')
        targets = pd.read_csv(ROOT/'results/round3/development_targets.csv', usecols=COLS)
        plan = plan_probes(targets)
        validate_plan(plan)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2)+'\n')
        print('Prepared 18 outcome-blind probes; no network requests or model fits.')
    else:
        fetch_probes(json.loads(args.plan.read_text()), args.output,
                     key=os.environ.get('TENNIS_RAPIDAPI_KEY', ''))


if __name__ == '__main__':
    main()
