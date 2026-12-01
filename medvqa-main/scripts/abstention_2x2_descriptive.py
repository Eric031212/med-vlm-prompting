"""Descriptive extras for the pre-registered 2x2 (reports/PREREG_ABSTENTION_2026-11-16.md, 'Descriptive results'):
closed/open lenient accuracy per cell, and the share of items fixed by B0n (B0 wrong -> B0n right) and by B1u
(B0 wrong -> B1u right) that were B0 abstentions. No tests; run after scripts/abstention_2x2.py.

  python scripts/abstention_2x2_descriptive.py
"""
import csv

from abstention_2x2 import BASE_TAG, NEW_TAG, OUT
from abstention_decomposition import RULE_PATH, classify
from common import read_json
from v3_test_analysis import DATASETS, load

CELL_SRC = {'B0': 'S0', 'B1': 'S1', 'B0n': 'B0n', 'B1u': 'B1u'}


def main():
    rule = read_json(RULE_PATH)
    rows = []
    for m in BASE_TAG:
        for ds in DATASETS:
            recs = load(m, ds, BASE_TAG[m]) + load(m, ds, NEW_TAG)
            by = {}
            for r in recs:
                for cell, src in CELL_SRC.items():
                    if r['strategy'] == src:
                        by.setdefault(cell, {})[r['sample_id']] = r
            b0 = by['B0']
            row = {'model': m, 'dataset': ds}
            for cell in ('B0', 'B0n', 'B1u', 'B1'):
                for t in ('CLOSED', 'OPEN'):
                    v = [bool(r['lenient']) for r in by[cell].values() if r['answer_type'] == t]
                    row[f'{cell}_{t.lower()}'] = round(100 * sum(v) / len(v), 1) if v else None
            for cell in ('B0n', 'B1u'):
                fixed = [k for k, r in by[cell].items() if r['lenient'] and not b0[k]['lenient']]
                abst = sum(classify(b0[k]['answer'], rule) == 'abstain' for k in fixed)
                row[f'{cell}_fixed'] = len(fixed)
                row[f'{cell}_fixed_from_B0_abstain_pct'] = round(100 * abst / len(fixed), 1) if fixed else None
            rows.append(row)
    with (OUT/'prereg_2x2_descriptive.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
