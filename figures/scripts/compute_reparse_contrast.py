"""MedGemma 27B CoT - B1 (S2 - S1) under the pre-registered re-parse of unclosed reasoning segments.

Reads: medvqa-main/analysis/reparse_scored/medgemma27b-<dataset>-test-v3h/scored.jsonl
Same paired image-cluster bootstrap and sign-flip test as the pre-registered 27B analysis
(medvqa-main/scripts/prereg_27b.py: cluster_test). Sensitivity analysis, not part of a Holm family.
Output: figures/data/reparse_contrast.csv
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'medvqa-main' / 'scripts'))
from prereg_27b import cluster_test  # noqa: E402

rows = []
for ds in ['vqarad', 'slake', 'pathvqa']:
    path = ROOT / 'medvqa-main' / 'analysis' / 'reparse_scored' / f'medgemma27b-{ds}-test-v3h' / 'scored.jsonl'
    by = {}
    for line in open(path):
        r = json.loads(line)
        by.setdefault(r['strategy'], {})[r['sample_id']] = (r['image_id'], bool(r['lenient']))
    ids = sorted(set(by['S2']) & set(by['S1']))
    res = cluster_test([by['S2'][k][1] - by['S1'][k][1] for k in ids], [by['S1'][k][0] for k in ids])
    rows.append({'model': 'medgemma27b', 'dataset': ds, 'contrast': 'S2-S1 (re-parse)', 'diff': round(res['diff'], 1),
                 'lo': round(res['lo'], 1), 'hi': round(res['hi'], 1), 'p': round(res['p'], 5), 'n': res['n']})
out = ROOT / 'results' / 'derived' / 'reparse_contrast.csv'
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
