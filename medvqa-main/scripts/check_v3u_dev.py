"""Dev checks for the abstention control runs (<model>-<ds>-dev-v3u): statuses, parse failures, cap hits,
abstention rate (frozen rule) and strict accuracy next to the model's S0/S1 dev runs. Used for the sign-off.

  python scripts/check_v3u_dev.py gemma3-4b [medgemma4b ...]
"""
import collections
import sys

from abstention_decomposition import DEV_TAGS, RULE_PATH, classify
from common import ROOT, read_json, read_jsonl
from p2_4b_analysis import dev_accuracy

rule = read_json(RULE_PATH)
for m in sys.argv[1:]:
    for ds in ['vqarad', 'slake', 'pathvqa']:
        run = f'{m}-{ds}-dev-v3u'
        preds = read_jsonl(ROOT/'runs'/run/'predictions.jsonl')
        acc = dev_accuracy(run)
        base = dev_accuracy(f'{m}-{ds}-dev-{DEV_TAGS[m]}')
        for s in ['B0n', 'B1u']:
            rows = [p for p in preds if p['strategy'] == s]
            st = collections.Counter(p['status'] for p in rows)
            none = sum(p['answer'] is None for p in rows)
            trunc = sum(any(g.get('truncated') for g in p['stages']) for p in rows)
            cls = collections.Counter(classify(p['answer'], rule) for p in rows)
            ref = 'S0' if s == 'B0n' else 'S1'
            print(f"{run} {s} n={len(rows)} status={dict(st)} parse_fail={none} truncated={trunc} "
                  f"abstain={cls['abstain']} hedge={cls['hedge']} strict={100*acc[s]:.1f} ({ref}={100*base[ref]:.1f})")
