#!/bin/bash
# Download SLAKE and PathVQA from pinned Hugging Face dataset commits (run on a machine with internet access).
# Writes data/raw/<name>/receipt.json with the revision and per-file SHA-256.
set -euo pipefail
cd "$(dirname "$0")/.."
HF="${HF_CLI:-hf}"
PY="${PYTHON:-python}"
fetch() {  # name repo revision
  local out="data/raw/$1"
  mkdir -p "$out"
  "$HF" download "$2" --repo-type dataset --revision "$3" --local-dir "$out"
  "$PY" - "$out" "$2" "$3" <<'PYEOF'
import hashlib, json, sys, datetime
from pathlib import Path
out, repo, rev = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
files = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
         for p in sorted(out.rglob('*')) if p.is_file() and '.cache' not in p.parts and p.name != 'receipt.json'
         and not p.parts[len(out.parts):][0] in ('imgs', 'images')}
json.dump({'repo': repo, 'revision': rev, 'downloaded_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'files': files}, open(out/'receipt.json', 'w'), indent=2)
PYEOF
}
fetch slake BoKelvin/SLAKE a9083ce6c34ac3ffb17671a605962924d8a8f9e9
[ -d data/raw/slake/imgs ] || (cd data/raw/slake && unzip -q imgs.zip)
fetch pathvqa flaviagiammarino/path-vqa 1685832883334b5bb5beaf4e4b333fdeecaa4ad9
