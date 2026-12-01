"""Bounded, cached development-history requests with no credential logging."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from scripts.probe_multibook_source import HOST, NoRedirect


class HistoryClient:
    def __init__(self, directory, max_requests=28):
        if not 1 <= max_requests <= 30:
            raise ValueError('Bound this continuation to at most 30 requests')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.directory/'requests.json'
        self.ledger = json.loads(self.ledger_path.read_text()) if self.ledger_path.exists() else []
        self.limit = max_requests
        self.key = os.environ.get('TENNIS_RAPIDAPI_KEY')
        self.opener = urllib.request.build_opener(NoRedirect)

    def get(self, route, params=None):
        """Only caller-reviewed development paths; refuse future dates/years."""
        if not route.startswith('/tennis/v2/') or any(x in route for x in ('://', '..', '?')):
            raise ValueError('Relative fixed-host API route required')
        params = params or {}
        years = re.findall(r'(?<!\d)(20\d{2})(?!\d)', route)
        if any(int(y) > 2023 or int(y) < 2021 for y in years):
            raise ValueError('Only development seasons 2021–2023 are allowed')
        if 'year' in params and int(params['year']) not in (2021, 2022, 2023):
            raise ValueError('Final holdout is closed')
        allowed = (re.fullmatch(r'/tennis/v2/atp/results/202[123]-\d\d-\d\d(?:/202[123]-\d\d-\d\d)?', route)
                   or re.fullmatch(r'/tennis/v2/matches/\d+-\d+-\d+-\d+/odds', route)
                   or route == '/tennis/v2/extend/api/historical-odds/history')
        if not allowed:
            raise ValueError('Route outside bounded history audit')
        if '/matches/' in route:
            # Opaque IDs must occur in hash-verified, development-only pages.
            from scripts.link_marathon_archive import load_cache
            source, _ = load_cache(self.directory)
            key = route.split('/')[-2]
            if key not in set(source.source_match_key) or params != {'source':'game','type':'atp'}:
                raise ValueError('Unverified development match or unexpected parameters')
        elif not years and 'year' not in params:
            raise ValueError('Explicit development year required')
        path = route+('?' + urllib.parse.urlencode(params) if params else '')
        name = hashlib.sha256(path.encode()).hexdigest()+'.json'
        file = self.directory/name
        if file.exists():
            return json.loads(file.read_text())
        if len(self.ledger) >= self.limit:
            raise RuntimeError('Local request budget exhausted; no further requests sent')
        if self.ledger and self.ledger[-1].get('remaining') is not None and self.ledger[-1]['remaining'] <= 0:
            raise RuntimeError('Free daily quota exhausted; no further requests sent')
        if not self.key:
            raise RuntimeError('TENNIS_RAPIDAPI_KEY is required locally')
        request = urllib.request.Request('https://'+HOST+path, headers={
            'X-RapidAPI-Key':self.key, 'X-RapidAPI-Host':HOST, 'Accept':'application/json'})
        start = time.monotonic()
        status, body, headers = None, None, {}
        try:
            with self.opener.open(request, timeout=45) as response:
                status, body, headers = response.status, response.read(), dict(response.headers)
        except urllib.error.HTTPError as error:
            status, body, headers = error.code, error.read(), dict(error.headers)
        except Exception:
            self.ledger.append(dict(path=path, status='transport_error', remaining=None))
            self.ledger_path.write_text(json.dumps(self.ledger,indent=2)+'\n')
            raise RuntimeError('API transport error; no automatic retry') from None
        folded = {k.lower():v for k,v in headers.items()}
        remaining = folded.get('x-ratelimit-requests-remaining')
        entry = dict(path=path,status=status,remaining=int(remaining) if remaining is not None else None,
                     reset_seconds=folded.get('x-ratelimit-requests-reset'), elapsed_seconds=round(time.monotonic()-start,3))
        self.ledger.append(entry)
        self.ledger_path.write_text(json.dumps(self.ledger,indent=2)+'\n')
        if status != 200:
            error_text = body.decode(errors='replace').replace(self.key,'[REDACTED]')[:600]
            entry['error_description'] = error_text
            self.ledger_path.write_text(json.dumps(self.ledger,indent=2)+'\n')
            raise RuntimeError(f'API HTTP {status}: {error_text}')
        payload = json.loads(body)
        # Source result labels may be present in an API response but are not
        # retained or consulted. Match/player sides remain source metadata.
        def strip_results(value):
            banned = {'result','match_winner','result_type','best_of','score','stats'}
            if isinstance(value, dict):
                return {k:strip_results(v) for k,v in value.items()
                        if k not in banned or (k=='result' and ('historical-odds' in route or route.endswith('/odds')))}
            if isinstance(value, list):
                return [strip_results(v) for v in value]
            return value
        safe = strip_results(payload)
        file.write_text(json.dumps(safe,ensure_ascii=False,indent=2)+'\n')
        entry.update(file=name,sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        self.ledger_path.write_text(json.dumps(self.ledger,indent=2)+'\n')
        print(f'API {len(self.ledger)}/{self.limit}: HTTP 200; free requests remaining={remaining}',flush=True)
        return safe
