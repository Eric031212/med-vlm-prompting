"""Within-model contrasts for the 27B tier (S1-S0, S2-S1, B3s-S1) with the same paired image-cluster
bootstrap and sign-flip test as the 4B/7B analysis (medvqa-main/scripts/v3_test_analysis.py: paired()).

These per-model 27B contrasts are NOT part of a Holm family: the pre-registered 27B family tests
S2-S1 and B3s-S1 (H2) and the 27B-vs-4B change in S1-S0 (H1), not S1-S0 itself. The S1-S0 rows written
here are descriptive (uncorrected) and exist only so the figures can show a CI for every model.
Output: figures/data/within_27b.csv
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'medvqa-main' / 'scripts'))
from v3_test_analysis import by_strategy, load, paired  # noqa: E402

rows = []
for m in ['gemma3-27b', 'medgemma27b']:
    for ds in ['vqarad', 'slake', 'pathvqa']:
        L = by_strategy(load(m, ds, 'v3h'))
        for a, b in [('S1', 'S0'), ('S2', 'S1'), ('B3s', 'S1')]:
            r = paired(L[a], L[b])
            rows.append({'model': m, 'dataset': ds, 'contrast': f'{a}-{b}', 'diff': round(r['diff'], 1),
                         'lo': round(r['lo'], 1), 'hi': round(r['hi'], 1), 'p': round(r['p'], 5), 'n': r['n']})
out = ROOT / 'results' / 'derived' / 'within_27b.csv'
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
