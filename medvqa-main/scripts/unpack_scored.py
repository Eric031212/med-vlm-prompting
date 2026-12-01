"""Unpack the released per-question scores into judge/runs/<run_id>/scored.jsonl, where the analysis scripts read them.

The released files omit the `reference` field (dataset content); the analysis scripts read references from data/,
so run the data steps of the README first. Only judge_validation.py needs the field and cannot be re-run from these files.

Usage (from medvqa-main/): python scripts/unpack_scored.py
"""
import gzip
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / 'results' / 'per_question'


def main() -> None:
    files = sorted(SOURCE.glob('*.scored.jsonl.gz'))
    if not files:
        raise SystemExit(f'no files found in {SOURCE}')
    for path in files:
        run_id = path.name[:-len('.scored.jsonl.gz')]
        out = ROOT / 'judge' / 'runs' / run_id / 'scored.jsonl'
        out.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, 'rb') as src, open(out, 'wb') as dst:
            shutil.copyfileobj(src, dst)
    print(f'unpacked {len(files)} runs into {ROOT / "judge" / "runs"}')


if __name__ == '__main__':
    main()
