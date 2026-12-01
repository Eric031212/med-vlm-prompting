"""V3c test analysis from judge/runs/*/scored.jsonl: accuracy tables, pre-registered paired comparisons with
Holm correction, seed spread and paraphrase range. Unresolved judge outputs (lenient None) count as incorrect.

Primary family (pre-registered; B3 was replaced by B3s in the 10-25 design revision), lenient:
  within each model x dataset: B1 - B0 (S1 - S0), B2 - B1 (S2 - S1), B3s - B1;
  across: medical - general per tier, at B0 and at B1: MedGemma - Gemma, Huatuo - Qwen, Lingshu - Qwen.
CIs: image-cluster bootstrap. p: image-cluster sign-flip permutation test. Everything else is exploratory.
"""
import csv
import statistics

import numpy as np

from common import ROOT, read_jsonl, write_json

MODELS = ['gemma3-4b', 'medgemma4b', 'qwen25vl7b', 'huatuo7b', 'lingshu7b']
DATASETS = ['vqarad', 'slake', 'pathvqa']
MAIN = ['S0', 'S1', 'S2', 'C0', 'B5', 'B3s']
WITHIN = [('S1', 'S0'), ('S2', 'S1'), ('B3s', 'S1')]
ACROSS = [('medgemma4b', 'gemma3-4b'), ('huatuo7b', 'qwen25vl7b'), ('lingshu7b', 'qwen25vl7b')]
OUT = ROOT/'analysis'/'v3c_test'


def load(model, ds, tag):
    return read_jsonl(ROOT/'judge'/'runs'/f'{model}-{ds}-test-{tag}'/'scored.jsonl')


def by_strategy(rows, metric='lenient'):
    out = {}
    for r in rows:
        out.setdefault(r['strategy'], {})[r['sample_id']] = (r['image_id'], bool(r[metric]))
    return out


def accuracy(col):
    return sum(c for _, c in col.values()) / len(col)


def paired(a, b, n_boot=5000, n_perm=20000, seed=42):
    """a, b: {sample_id: (image_id, correct)} on the same questions. Difference in points."""
    if set(a) != set(b):
        raise ValueError('Paired columns cover different questions')
    totals = {}
    for sid in a:
        totals[a[sid][0]] = totals.get(a[sid][0], 0) + int(a[sid][1]) - int(b[sid][1])
    sums, n = np.array(list(totals.values()), dtype=float), len(a)
    sizes = {}
    for sid in a:
        sizes[a[sid][0]] = sizes.get(a[sid][0], 0) + 1
    size = np.array([sizes[k] for k in totals], dtype=float)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(sums), [1 / len(sums)] * len(sums), size=n_boot)
    boot = (weights @ sums) / (weights @ size)
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(sums)))
    point = sums.sum() / n
    p = (1 + np.sum(np.abs(flips @ sums) / n >= abs(point) - 1e-12)) / (n_perm + 1)
    return {'diff': 100 * point, 'lo': 100 * float(np.quantile(boot, .025)), 'hi': 100 * float(np.quantile(boot, .975)),
            'p': float(p), 'n': n, 'n_images': len(sums)}


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]['p'])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * rows[i]['p']))
        rows[i]['p_holm'] = running
    return rows


def write_csv(name, rows):
    with (OUT/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    main_rows, primary, seeds, para = [], [], [], []
    cols = {}
    unresolved = 0
    for m in MODELS:
        ptag = 'v3cp1' if m == 'gemma3-4b' else 'v3cp'
        for ds in DATASETS:
            rows = load(m, ds, 'v3c')
            unresolved += sum(r['lenient'] is None for r in rows)
            L, S = by_strategy(rows), by_strategy(rows, 'strict')
            cols[m, ds] = L
            main_rows.append({'model': m, 'dataset': ds, 'n': len(L['S0']),
                              **{f'{s}_strict': round(100 * accuracy(S[s]), 1) for s in MAIN},
                              **{f'{s}_lenient': round(100 * accuracy(L[s]), 1) for s in MAIN}})
            for x, y in WITHIN:
                primary.append({'kind': 'within', 'model': m, 'dataset': ds, 'contrast': f'{x}-{y}', **paired(L[x], L[y])})
            for s in ['S0', 'S1', 'S2', 'B5', 'B3s']:
                vals = [accuracy(by_strategy(load(m, ds, f'v3c-s{k}'))[s]) for k in (1, 2, 3)]
                seeds.append({'model': m, 'dataset': ds, 'strategy': s, 'greedy': round(100 * accuracy(L[s]), 1),
                              'seed_mean': round(100 * statistics.mean(vals), 1),
                              'seed_sd': round(100 * statistics.stdev(vals), 1),
                              'seed_min': round(100 * min(vals), 1), 'seed_max': round(100 * max(vals), 1)})
            P = by_strategy(load(m, ds, ptag))
            for branch, base in [('P1', 'S1'), ('P2', 'S2')]:
                vals = [100 * accuracy(c) for s, c in sorted(P.items()) if s.startswith(branch + '.')]
                if vals:
                    para.append({'model': m, 'dataset': ds, 'branch': branch, 'original': round(100 * accuracy(L[base]), 1),
                                 'min': round(min(vals), 1), 'median': round(statistics.median(vals), 1),
                                 'max': round(max(vals), 1), 'range': round(max(vals) - min(vals), 1), 'k': len(vals)})
    for a, b in ACROSS:
        for ds in DATASETS:
            for s in ['S0', 'S1']:
                primary.append({'kind': 'across', 'model': f'{a}-{b}', 'dataset': ds, 'contrast': s,
                                **paired(cols[a, ds][s], cols[b, ds][s])})
    holm(primary)
    for r in primary:
        for k in ['diff', 'lo', 'hi']:
            r[k] = round(r[k], 1)
        r['p'], r['p_holm'] = round(r['p'], 5), round(r['p_holm'], 5)
    write_csv('main_table.csv', main_rows)
    write_csv('primary_comparisons.csv', primary)
    write_csv('seed_spread.csv', seeds)
    write_csv('paraphrase_range.csv', para)
    write_json(OUT/'meta.json', {'family_size': len(primary), 'unresolved_judge_rows_main_runs': unresolved,
                                 'metric': 'lenient; unresolved judge outputs count as incorrect'})
    print('family', len(primary), 'unresolved in main runs', unresolved)


if __name__ == '__main__':
    main()
