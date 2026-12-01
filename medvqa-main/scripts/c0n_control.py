"""Pre-registered no-image control without the abstention option.

Cells (lenient; judge-unresolved counts as wrong): C0 from the existing test runs (v3c for 4B/7B, v3h for 27B),
B0n from <model>-<ds>-test-v3u, C0n from <model>-<ds>-test-v3n.
Primary family (Holm): N = C0n - C0 and V = B0n - C0n per model x dataset, and medical - general at C0n.
Descriptive: closed/open accuracy, refusal rate under C0n, and question-only baselines fixed from the dev references.

  python scripts/c0n_control.py
"""
import collections
import csv
import sys

from abstention_decomposition import RULE_PATH, classify
from common import ROOT, read_json, read_jsonl, write_json
from v3_test_analysis import DATASETS, by_strategy, holm, load, paired

OUT = ROOT/'analysis'/'c0n'
BASE_TAG = {'gemma3-4b': 'v3c', 'medgemma4b': 'v3c', 'qwen25vl7b': 'v3c', 'huatuo7b': 'v3c', 'lingshu7b': 'v3c',
            'gemma3-27b': 'v3h', 'medgemma27b': 'v3h'}
PAIRS = [('medgemma4b', 'gemma3-4b'), ('medgemma27b', 'gemma3-27b'), ('huatuo7b', 'qwen25vl7b'), ('lingshu7b', 'qwen25vl7b')]
NEW_TAG, B0N_TAG = 'v3n', 'v3u'


def cells(model, ds):
    if not (ROOT/'judge'/'runs'/f'{model}-{ds}-test-{NEW_TAG}'/'scored.jsonl').exists():
        return None
    old, b0n, new = load(model, ds, BASE_TAG[model]), load(model, ds, B0N_TAG), load(model, ds, NEW_TAG)
    col = {'C0': by_strategy(old)['C0'], 'B0n': by_strategy(b0n)['B0n'], 'C0n': by_strategy(new)['C0n']}
    ans = {'C0n': {r['sample_id']: r['answer'] for r in new if r['strategy'] == 'C0n'}}
    return col, ans


def baselines(ds):
    """Majority dev answers (closed and open), fixed from the dev references only."""
    norm = lambda s: ' '.join(str(s).lower().strip().rstrip('.').split())
    inputs = {r['sample_id']: r for r in read_jsonl(ROOT/'data'/ds/'inputs.jsonl')}
    refs = {r['sample_id']: r['answer'] for r in read_jsonl(ROOT/'data'/ds/'references.jsonl')}
    dev = read_json(ROOT/'data'/ds/'manifests'/'dev.json')['sample_ids']
    out = {}
    for t in ('CLOSED', 'OPEN'):
        c = collections.Counter(norm(refs[i]) for i in dev if inputs[i]['answer_type'] == t)
        out[t] = c.most_common(1)[0][0] if c else None
    return out, inputs, refs, norm


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rule = read_json(RULE_PATH)
    data, missing, rows, desc = {}, [], [], []
    for m in BASE_TAG:
        for ds in DATASETS:
            c = cells(m, ds)
            if c is None:
                missing.append(f'{m}-{ds}')
            else:
                data[m, ds] = c
    base = {ds: baselines(ds) for ds in DATASETS}
    for (m, ds), (col, ans) in data.items():
        (maj, inputs, refs, norm) = base[ds]
        for cell in ('C0', 'C0n', 'B0n'):
            v = col[cell]
            row = {'model': m, 'dataset': ds, 'cell': cell, 'n': len(v),
                   'acc': round(100 * sum(c for _, c in v.values()) / len(v), 1)}
            for t in ('CLOSED', 'OPEN'):
                ids = [k for k in v if inputs[k]['answer_type'] == t]
                row[f'acc_{t.lower()}'] = round(100 * sum(v[k][1] for k in ids) / len(ids), 1) if ids else None
            if cell == 'C0n':
                row['refusal_pct'] = round(100 * sum(classify(a, rule) == 'abstain' for a in ans['C0n'].values()) / len(v), 1)
            desc.append(row)
        rows.append({'kind': 'within', 'model': m, 'dataset': ds, 'contrast': 'N', 'a': 'C0n', 'b': 'C0', **paired(col['C0n'], col['C0'])})
        rows.append({'kind': 'within', 'model': m, 'dataset': ds, 'contrast': 'V', 'a': 'B0n', 'b': 'C0n', **paired(col['B0n'], col['C0n'])})
    for med, gen in PAIRS:
        for ds in DATASETS:
            if (med, ds) in data and (gen, ds) in data:
                rows.append({'kind': 'across', 'model': f'{med}-{gen}', 'dataset': ds, 'contrast': 'C0n', 'a': med, 'b': gen,
                             **paired(data[med, ds][0]['C0n'], data[gen, ds][0]['C0n'])})
    if not rows:
        sys.exit('No v3n test runs judged yet')
    holm(rows)
    for r in rows:
        for k in ('diff', 'lo', 'hi'):
            r[k] = round(r[k], 1)
        r['sig'] = r['p_holm'] < .05
    # question-only baselines on the test manifests (strict match to the majority dev answer)
    bl = []
    for ds in DATASETS:
        maj, inputs, refs, norm = base[ds]
        test = sorted(next(iter(data[k][0]['C0n'] for k in data if k[1] == ds), []))
        for t in ('CLOSED', 'OPEN'):
            ids = [i for i in test if inputs[i]['answer_type'] == t]
            hit = sum(norm(refs[i]) == maj[t] for i in ids)
            bl.append({'dataset': ds, 'answer_type': t, 'majority_dev_answer': maj[t], 'n': len(ids),
                       'acc': round(100 * hit / len(ids), 1) if ids else None})
    for name, out in [('c0n_contrasts.csv', rows), ('c0n_cells.csv', desc), ('c0n_baselines.csv', bl)]:
        with (OUT/name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in out for k in r)))
            w.writeheader()
            w.writerows(out)
    write_json(OUT/'c0n_meta.json', {'family_size': len(rows), 'missing_runs': missing})
    print('family', len(rows), 'missing', missing)
    for r in rows:
        print(r['kind'], r['model'], r['dataset'], r['contrast'], r['diff'], f"[{r['lo']}, {r['hi']}]", f"p_holm={r['p_holm']:.3g}")


if __name__ == '__main__':
    main()
