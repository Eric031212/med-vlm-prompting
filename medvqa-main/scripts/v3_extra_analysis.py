"""Exploratory V3c test summaries: calibration table and paraphrases selected on dev (never on test).

Selection: per model x dataset x branch, the paraphrase with the best dev accuracy (strict plus the yes/no rule, since
dev P answers were not judged; ties go to the lowest index). The original prompt was also fixed on dev earlier.
"""
import csv

from common import ROOT, read_json, read_jsonl
from score import score_rows
from v3_test_analysis import DATASETS, MODELS, OUT, by_strategy, load, paired


def dev_accuracy(run_id):
    data = ROOT/'data'/read_json(ROOT/'runs'/run_id/'freeze.json')['dataset']
    inputs = {r['sample_id']: r for r in read_jsonl(data/'inputs.jsonl')}
    refs = {r['sample_id']: r['answer'] for r in read_jsonl(data/'references.jsonl')}
    acc = {}
    for r in score_rows(read_jsonl(ROOT/'runs'/run_id/'predictions.jsonl'), inputs, refs):
        acc.setdefault(r['strategy'], []).append(bool(r['strict']))
    return {s: sum(v) / len(v) for s, v in acc.items()}


rows = []
for m in MODELS:
    ptag = 'v3cp1' if m == 'gemma3-4b' else 'v3cp'
    for ds in DATASETS:
        dev = dev_accuracy(f'{m}-{ds}-dev-{ptag}')
        test_p, test_o = by_strategy(load(m, ds, ptag)), by_strategy(load(m, ds, 'v3c'))
        for branch, base in [('P1', 'S1'), ('P2', 'S2')]:
            names = [f'{branch}.{k}' for k in range(10) if f'{branch}.{k}' in test_p]
            if names:
                pick = max(names, key=lambda s: dev[s])
                d = paired(test_p[pick], test_o[base])
                rows.append({'model': m, 'dataset': ds, 'branch': branch, 'picked': pick, 'dev_acc': round(100 * dev[pick], 1),
                             'test_minus_original': round(d['diff'], 1), 'lo': round(d['lo'], 1), 'hi': round(d['hi'], 1)})
with (OUT/'paraphrase_dev_selected.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(*r.values())
cal = []
for m in MODELS:
    for ds in DATASETS:
        c = read_json(ROOT/'runs'/f'{m}-{ds}-test-v3c'/'calibration.json')
        cal.append({'model': m, 'dataset': ds, **{k: c[k] for k in c if isinstance(c[k], (int, float))}})
print(list(read_json(ROOT/'runs'/'gemma3-4b-slake-test-v3c'/'calibration.json').keys()))
