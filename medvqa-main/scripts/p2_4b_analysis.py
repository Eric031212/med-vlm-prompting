"""Exploratory: 4B P2 (10 CoT paraphrases) on test, completing the paraphrase-robustness table for the 4B tier.

Same definitions as the 7B rows of analysis/v3c_test/paraphrase_range.csv (v3_test_analysis.py) and of
paraphrase_dev_selected.csv (v3_extra_analysis.py): lenient accuracy, unresolved judge outputs count as wrong;
the dev-selected paraphrase is the best one by dev strict accuracy (dev P answers are not judged; ties -> lowest index).
Runs: <m>-<ds>-{dev,test}-v3cp2; original S2 from <m>-<ds>-test-v3c. Not in any Holm family.

  python scripts/p2_4b_analysis.py
"""
import csv
import statistics

from common import ROOT, read_json, read_jsonl
from score import score_rows
from v3_test_analysis import DATASETS, accuracy, by_strategy, load, paired

OUT = ROOT/'analysis'/'p2_4b'
MODELS = ['gemma3-4b', 'medgemma4b']


def dev_accuracy(run_id):
    """Copied from v3_extra_analysis.py (that module runs its analysis on import)."""
    data = ROOT/'data'/read_json(ROOT/'runs'/run_id/'freeze.json')['dataset']
    inputs = {r['sample_id']: r for r in read_jsonl(data/'inputs.jsonl')}
    refs = {r['sample_id']: r['answer'] for r in read_jsonl(data/'references.jsonl')}
    acc = {}
    for r in score_rows(read_jsonl(ROOT/'runs'/run_id/'predictions.jsonl'), inputs, refs):
        acc.setdefault(r['strategy'], []).append(bool(r['strict']))
    return {s: sum(v) / len(v) for s, v in acc.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng_rows, sel_rows = [], []
    for m in MODELS:
        for ds in DATASETS:
            P = by_strategy(load(m, ds, 'v3cp2'))
            orig = by_strategy(load(m, ds, 'v3c'))
            names = [f'P2.{k}' for k in range(10) if f'P2.{k}' in P]
            vals = {s: 100 * accuracy(P[s]) for s in names}
            rng_rows.append({'model': m, 'dataset': ds, 'branch': 'P2', 'original': round(100 * accuracy(orig['S2']), 1),
                             'S1': round(100 * accuracy(orig['S1']), 1),
                             'min': round(min(vals.values()), 1), 'median': round(statistics.median(vals.values()), 1),
                             'max': round(max(vals.values()), 1), 'range': round(max(vals.values()) - min(vals.values()), 1),
                             'k': len(vals)})
            dev = dev_accuracy(f'{m}-{ds}-dev-v3cp2')
            pick = max(names, key=lambda s: (dev[s], -names.index(s)))
            d = paired(P[pick], orig['S2'])
            e = paired(P[pick], orig['S1'])
            sel_rows.append({'model': m, 'dataset': ds, 'branch': 'P2', 'picked': pick, 'dev_acc': round(100 * dev[pick], 1),
                             'test_acc': round(vals[pick], 1),
                             'test_minus_original': round(d['diff'], 1), 'lo': round(d['lo'], 1), 'hi': round(d['hi'], 1),
                             'test_minus_S1': round(e['diff'], 1), 'lo_S1': round(e['lo'], 1), 'hi_S1': round(e['hi'], 1)})
    for name, rows in [('paraphrase_range_4b_p2.csv', rng_rows), ('paraphrase_dev_selected_4b_p2.csv', sel_rows)]:
        with (OUT/name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            print(*r.values())


if __name__ == '__main__':
    main()
