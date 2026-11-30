"""Run from the pinned checkout with its .venv interpreter."""
import hashlib
import json
import ssl
import shutil
import subprocess
import sys
import time
from urllib.error import URLError
from pathlib import Path
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor

root = Path.cwd()
index = root / 'docs/archive'
cache = root.parent / 'release'
cache.mkdir(exist_ok=True)
for name in ('manifest.json', 'files.csv', 'SHA256SUMS'):
    shutil.copyfile(index / name, cache / name)
manifest = json.loads((index / 'manifest.json').read_text())
base = 'https://github.com/{release_repository}/releases/download/{release_tag}/'.format(**manifest)

def download(asset):
    name = asset['name']
    path = cache / name
    if not path.exists():
        temp = path.with_suffix('.partial')
        for attempt in range(3):
            try:
                request = Request(base + name, headers={'User-Agent':'CSE158-reproduction'})
                context = ssl.create_default_context(cafile='/etc/ssl/cert.pem')
                with urlopen(request, timeout=90, context=context) as response, temp.open('wb') as output:
                    shutil.copyfileobj(response, output)
                break
            except (URLError, TimeoutError):
                temp.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        if temp.stat().st_size != asset['bytes'] or hashlib.sha256(temp.read_bytes()).hexdigest() != asset['sha256']:
            raise ValueError(f'Downloaded archive mismatch: {name}')
        temp.replace(path)
    if path.stat().st_size != asset['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != asset['sha256']:
        raise ValueError(f'Archive mismatch: {name}')

names = {name for group in manifest['groups'] if group['round'] <= 4 for name in group['assets']}
with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(download, (a for a in manifest['assets'] if a['name'] in names)))
for number in range(1, 5):
    subprocess.run([sys.executable, '-m', 'scripts.verify_experiment_archive', '--directory', str(cache), '--round', str(number), '--restore', str(root), '--report', str(cache/f'check-{number}.json')], check=True)
