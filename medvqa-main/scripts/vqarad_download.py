"""Download the original OSF VQA-RAD release (CC0) into data/raw/vqarad/; verify the published SHA-256 hashes.

Next step: python scripts/vqarad_audit.py
"""
import json
import urllib.request
import zipfile
from pathlib import Path
from common import ROOT, now, sha, write_json

RAW = ROOT / 'data/raw/vqarad'

def fetch(url, path, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and expected and sha(path) == expected:
        return
    temp = path.with_suffix(path.suffix + '.part')
    with urllib.request.urlopen(url, timeout=90) as r, temp.open('wb') as f:
        while True:
            block = r.read(1024 * 1024)
            if not block:
                break
            f.write(block)
    if expected and sha(temp) != expected:
        raise ValueError('SHA-256 mismatch: ' + str(path))
    temp.replace(path)

def get_json(url, name):
    fetch(url, RAW / name)
    return json.loads((RAW / name).read_text())

def main():
    node = get_json('https://api.osf.io/v2/nodes/89kps/', 'osf_node.json')
    listing = get_json('https://api.osf.io/v2/nodes/89kps/files/osfstorage/', 'osf_files.json')
    license_url = node['data']['relationships']['license']['links']['related']['href']
    get_json(license_url, 'osf_license.json')
    artifacts = []
    for entry in listing['data']:
        a = entry['attributes']
        if a['name'] not in ['VQA_RAD Dataset Public.json', 'Readme.docx']:
            continue
        target = RAW / a['name']
        fetch(entry['links']['download'], target, a['extra']['hashes']['sha256'])
        artifacts.append({'path': str(target.relative_to(ROOT)), 'url': entry['links']['download'],
                          'sha256': sha(target), 'bytes': target.stat().st_size,
                          'version': a['current_version'], 'modified': a['date_modified']})
    folder = next(e for e in listing['data'] if e['attributes']['kind'] == 'folder')
    url = folder['links']['upload'] + '?zip='
    archive = RAW / 'images.zip'
    if not archive.exists():
        fetch(url, archive)
    image_dir = RAW / 'images'
    image_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        if bad:
            raise ValueError('Corrupt zip member: ' + bad)
        for info in z.infolist():
            if info.is_dir():
                continue
            target = image_dir / Path(info.filename).name
            target.write_bytes(z.read(info))
    artifacts.append({'path': str(archive.relative_to(ROOT)), 'url': url,
                      'sha256': sha(archive), 'bytes': archive.stat().st_size,
                      'version': 'OSF folder snapshot; individual published hashes verified below'})
    entries = []
    next_url = folder['relationships']['files']['links']['related']['href'] + '?page[size]=100'
    while next_url:
        with urllib.request.urlopen(next_url, timeout=60) as r:
            page = json.load(r)
        entries.extend(page['data'])
        next_url = page['links']['next']
    write_json(RAW / 'osf_image_files.json', entries)
    for e in entries:
        a = e['attributes']
        p = image_dir / a['name']
        if sha(p) != a['extra']['hashes']['sha256']:
            raise ValueError('Image SHA-256 mismatch: ' + a['name'])
    write_json(RAW / 'download_manifest.json', {'downloaded_at': now(), 'source': 'https://osf.io/89kps/',
        'artifacts': artifacts, 'images_verified_against_osf': len(entries)})
    print(json.dumps({'downloaded_files': len(entries), 'artifacts': artifacts}, indent=2))

if __name__ == '__main__':
    main()
