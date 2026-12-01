"""No-image control (C0): refusal rate, and accuracy when the model does answer. Descriptive.

Uses the abstention rule frozen on dev (analysis/abstention/abstention_rule.json) on the existing test runs
(v3c for 4B/7B, v3h for 27B). "uncertain" counts as wrong in lenient accuracy.
Output: analysis/abstention/c0_refusal_test.csv

  python scripts/c0_refusal.py
"""
import csv

from abstention_2x2 import BASE_TAG
from abstention_decomposition import RULE_PATH, classify
from common import ROOT, read_json
from v3_test_analysis import DATASETS, load

rule = read_json(RULE_PATH)
rows = []
for m, tag in BASE_TAG.items():
    for ds in DATASETS:
        rs = [r for r in load(m, ds, tag) if r['strategy'] == 'C0']
        cls = [classify(r['answer'], rule) for r in rs]
        ab = [c == 'abstain' for c in cls]
        ans = [r for r, a in zip(rs, ab) if not a]
        rows.append({'model': m, 'dataset': ds, 'n': len(rs), 'acc': round(100 * sum(bool(r['lenient']) for r in rs) / len(rs), 1),
                     'abstain_pct': round(100 * sum(ab) / len(rs), 1), 'hedge_pct': round(100 * sum(c == 'hedge' for c in cls) / len(rs), 1),
                     'n_answered': len(ans),
                     'acc_answered': round(100 * sum(bool(r['lenient']) for r in ans) / len(ans), 1) if ans else ''})
out = ROOT/'analysis'/'abstention'/'c0_refusal_test.csv'
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
