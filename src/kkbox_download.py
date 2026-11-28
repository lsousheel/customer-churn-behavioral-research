"""Download official competition archives without forwarding credentials to storage hosts."""
import argparse
import base64
import hashlib
import json
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/raw/kkbox'
BASE = 'https://www.kaggle.com/api/v1/competitions/data/download/kkbox-churn-prediction-challenge/'
FILES = {'train_v2.csv.7z': 32818991, 'transactions.csv.7z': 707508779,
         'user_logs.csv.7z': 7136060375}


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        nxt = super().redirect_request(req, fp, code, msg, headers, newurl)
        if urlparse(req.full_url).hostname != urlparse(newurl).hostname:
            nxt.remove_header('Authorization')
        return nxt


def download(name):
    expected = FILES[name]
    DEST.mkdir(parents=True, exist_ok=True)
    target = DEST / name
    if target.exists() and target.stat().st_size == expected:
        print(f'Already downloaded: {name}', flush=True)
        return
    credentials = json.loads((Path.home() / '.kaggle/kaggle.json').read_text())
    token = base64.b64encode((credentials['username'] + ':' + credentials['key']).encode()).decode()
    req = urllib.request.Request(BASE + name, headers={'Authorization': 'Basic ' + token})
    partial = target.with_suffix(target.suffix + '.part')
    digest = hashlib.sha256()
    total = 0
    last = time.monotonic()
    with urllib.request.build_opener(SafeRedirect()).open(req, timeout=120) as response, partial.open('wb') as out:
        while chunk := response.read(4 * 1024 * 1024):
            out.write(chunk)
            digest.update(chunk)
            total += len(chunk)
            if time.monotonic() - last > 15:
                print(f'{name}: {total / expected:.1%} ({total:,} bytes)', flush=True)
                last = time.monotonic()
    if total != expected:
        raise ValueError(f'{name}: expected {expected} bytes, got {total}')
    partial.replace(target)
    manifest_path = DEST / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[name] = {'bytes': total, 'sha256': digest.hexdigest(), 'source': BASE + name,
                      'downloaded_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f'Complete: {name}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('files', nargs='*', choices=list(FILES), default=list(FILES))
    args = parser.parse_args()
    for filename in args.files:
        download(filename)
