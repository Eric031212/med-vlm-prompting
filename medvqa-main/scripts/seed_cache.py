"""Seed a new run's cache with identical model calls from an earlier run (e.g. an earlier dev run).

For every question of the target manifest and every single-stage strategy given, the request and cache
key are recomputed with the current code (run_strategies.cache_identity). A source cache file is copied only
if a file with exactly that key exists, so only byte-identical requests (same prompt, model, revision, dtype,
caps, stop and scoring rules) are reused. Nothing is copied for greedy-vs-sampled mismatches or changed prompts.

  python scripts/seed_cache.py --source-run "runs/gemma3-4b-slake-dev-v3b" \
      --config configs/gemma3-4b.yaml --dataset slake --manifest dev --strategies S0,S1,S2,C0 \
      --run-id gemma3-4b-slake-dev-v3
"""
import argparse
import shutil
from pathlib import Path

import yaml

import strategies as st
from common import ROOT, read_json, read_jsonl
from run_strategies import cache_identity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-run', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--strategies', required=True)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--harness', default='native')
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT/args.config).read_text())
    prompts = st.load_prompts()
    src = Path(args.source_run).resolve()/'cache'
    dst = ROOT/'runs'/args.run_id/'cache'
    if (ROOT/'runs'/args.run_id/'predictions.jsonl').exists():
        raise SystemExit('Target run already has predictions; seed only before the first job starts.')
    records = {r['sample_id']: r for r in read_jsonl(ROOT/'data'/args.dataset/'inputs.jsonl')}
    ids = read_json(ROOT/'data'/args.dataset/'manifests'/(args.manifest + '.json'))['sample_ids']
    copied = missing = 0
    for strategy in args.strategies.split(','):
        if len(st.STAGES[strategy]) != 1 or strategy in ('S4', 'B3'):
            raise SystemExit('Only single-stage, unsampled, self-contained strategies can be seeded: ' + strategy)
        for sid in ids:
            req = st.build_request(records[sid], st.STAGES[strategy][0], prompts, cfg['max_new_tokens'], harness=args.harness)
            key = cache_identity(req, cfg, sid)[0]
            if (src/(key + '.json')).exists():
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src/(key + '.json'), dst/(key + '.json'))
                copied += 1
            else:
                missing += 1
    print(f'{args.run_id}: copied {copied}, not found {missing}')


if __name__ == '__main__':
    main()
