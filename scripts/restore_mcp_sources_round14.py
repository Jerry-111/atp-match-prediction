"""Restore every hash-pinned acquisition file without rewriting the manifest.

Reproduction-only helper, added after the frozen experiment. This includes the
metadata-path API ledger required by the independent source auditor.
"""
from __future__ import annotations

import hashlib
import json

from scripts.mcp_source_round14 import ROOT, _request


def main():
    directory = ROOT / 'results/round14'
    path = directory / 'source_manifest.json'
    audit = json.loads((directory / 'source_artifact_audit.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != audit['source_manifest_sha256']:
        raise ValueError('Use the independently audited source manifest')
    manifest = json.loads(path.read_text())
    sources = [manifest['metadata_history_api']]
    # Preserve the exact acquisition response: GitHub can change API JSON
    # serialization even when the bounded commit history itself is unchanged.
    history_bytes = (directory / 'source_metadata_history_api.json').read_bytes()
    if hashlib.sha256(history_bytes).hexdigest() != sources[0]['sha256']:
        raise ValueError('Bundled history response must match the original acquisition hash')
    for snapshot in manifest['snapshots']:
        sources.extend(snapshot[key] for key in ('metadata', 'serve_direction')
                       if snapshot[key]['status'] == 'present')
    cache = (ROOT / 'data/raw/mcp_round14').resolve()
    for source in sources:
        destination = (ROOT / source['path']).resolve()
        if not destination.is_relative_to(cache):
            raise ValueError('Pinned source path must remain in the MCP cache')
        if source is sources[0] and not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(history_bytes)
        _request(source['url'], destination, expected_sha=source['sha256'])
    print(f'Verified/restored {len(sources)} pinned files; manifest unchanged; no fitting.')


if __name__ == '__main__':
    main()
