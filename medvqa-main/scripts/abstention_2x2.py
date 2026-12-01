"""Pre-registered 2x2 abstention x format analysis (reports/PREREG_ABSTENTION_2026-11-16.md).

Cells: B0 = S0 and B1 = S1 from the existing test runs (v3c for 4B/7B, v3h for 27B); B0n and B1u from <model>-<ds>-test-v3u.
Lenient accuracy (unresolved judge outputs count as wrong). Within-model contrasts F0, F1, A0, A1 and the interaction I,
plus medical - general at B0n and B1u; one Holm family over every contrast whose runs exist (missing tiers are listed).

  python scripts/abstention_2x2.py
"""
import csv
import sys

from abstention_decomposition import RULE_PATH, classify
from common import ROOT, read_json, write_json
from prereg_27b import cluster_test
from v3_test_analysis import DATASETS, by_strategy, holm, load, paired

OUT = ROOT/'analysis'/'abstention'
BASE_TAG = {'gemma3-4b': 'v3c', 'medgemma4b': 'v3c', 'qwen25vl7b': 'v3c', 'huatuo7b': 'v3c', 'lingshu7b': 'v3c',
            'gemma3-27b': 'v3h', 'medgemma27b': 'v3h'}
PAIRS = [('medgemma4b', 'gemma3-4b'), ('medgemma27b', 'gemma3-27b'), ('huatuo7b', 'qwen25vl7b'), ('lingshu7b', 'qwen25vl7b')]
NEW_TAG = 'v3u'


def cells(model, ds):
    path = ROOT/'judge'/'runs'/f'{model}-{ds}-test-{NEW_TAG}'/'scored.jsonl'
    if not path.exists():
        return None
    old, new = load(model, ds, BASE_TAG[model]), load(model, ds, NEW_TAG)
    col = {**{k: v for k, v in by_strategy(old).items() if k in ('S0', 'S1')},
           **{k: v for k, v in by_strategy(new).items() if k in ('B0n', 'B1u')}}
    answers = {}
    for r in old + new:
        if r['strategy'] in ('S0', 'S1', 'B0n', 'B1u'):
            answers.setdefault(r['strategy'], {})[r['sample_id']] = r['answer']
    return {'B0': col['S0'], 'B1': col['S1'], 'B0n': col['B0n'], 'B1u': col['B1u']}, \
           {'B0': answers['S0'], 'B1': answers['S1'], 'B0n': answers['B0n'], 'B1u': answers['B1u']}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rule = read_json(RULE_PATH)
    data, missing, rows, desc = {}, [], [], []
    for m in BASE_TAG:
        for ds in DATASETS:
            c = cells(m, ds)
            if c is None:
                missing.append(f'{m}-{ds}')
                continue
            data[m, ds] = c
    for (m, ds), (col, ans) in data.items():
        for cell in ('B0', 'B0n', 'B1u', 'B1'):
            v, a = col[cell], ans[cell]
            cls = {k: classify(a[k], rule) for k in v}
            answered = [k for k in v if cls[k] != 'abstain']
            desc.append({'model': m, 'dataset': ds, 'cell': cell, 'n': len(v),
                         'acc': round(100 * sum(c for _, c in v.values()) / len(v), 1),
                         'abstain_pct': round(100 * (len(v) - len(answered)) / len(v), 1),
                         'coverage_pct': round(100 * len(answered) / len(v), 1),
                         'acc_answered': round(100 * sum(v[k][1] for k in answered) / len(answered), 1) if answered else None})
        for cid, a, b in [('F0', 'B1', 'B0n'), ('F1', 'B1u', 'B0'), ('A0', 'B0n', 'B0'), ('A1', 'B1', 'B1u')]:
            rows.append({'kind': 'within', 'model': m, 'dataset': ds, 'contrast': cid, 'a': a, 'b': b, **paired(col[a], col[b])})
        ids = sorted(col['B0'])
        vals = [int(col['B1'][k][1]) - int(col['B0n'][k][1]) - int(col['B1u'][k][1]) + int(col['B0'][k][1]) for k in ids]
        rows.append({'kind': 'within', 'model': m, 'dataset': ds, 'contrast': 'I', 'a': '(B1-B0n)', 'b': '(B1u-B0)',
                     **cluster_test(vals, [col['B0'][k][0] for k in ids])})
    for med, gen in PAIRS:
        for ds in DATASETS:
            if (med, ds) in data and (gen, ds) in data:
                for cell in ('B0n', 'B1u'):
                    rows.append({'kind': 'across', 'model': f'{med}-{gen}', 'dataset': ds, 'contrast': cell, 'a': med, 'b': gen,
                                 **paired(data[med, ds][0][cell], data[gen, ds][0][cell])})
    if not rows:
        sys.exit('No v3u test runs judged yet')
    holm(rows)
    for r in rows:
        for k in ('diff', 'lo', 'hi'):
            r[k] = round(r[k], 1)
        r['sig'] = r['p_holm'] < .05
    for name, out in [('prereg_2x2_contrasts.csv', rows), ('prereg_2x2_cells.csv', desc)]:
        with (OUT/name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
    write_json(OUT/'prereg_2x2_meta.json', {'family_size': len(rows), 'missing_runs': missing})
    print('family', len(rows), 'missing', missing)
    for r in rows:
        print(r['kind'], r['model'], r['dataset'], r['contrast'], r['diff'], f"[{r['lo']}, {r['hi']}]", f"p_holm={r['p_holm']:.3g}")


if __name__ == '__main__':
    main()
