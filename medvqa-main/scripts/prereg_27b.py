"""Pre-registered 27B analysis (reports/PREREG_27B_2026-11-02.md): H1-H4, Holm over 28 contrasts.

Lenient accuracy from judge/runs/*/scored.jsonl; unresolved judge outputs count as wrong.
All contrasts use the same question set in both arms. CIs: image-cluster bootstrap (5,000).
p: image-cluster sign-flip test (20,000) for paired differences; for H4 swap rates, an image-level permutation
that exchanges the two models' outcomes within each image (both models answered the same questions).

  python scripts/prereg_27b.py            # H4 is reported as pending until both 27B flip runs exist
"""
import csv
from pathlib import Path

import numpy as np

from common import PROJECT, ROOT, read_jsonl, write_json
from laterality import rows as flip_rows
from v3_test_analysis import DATASETS, by_strategy, holm, load, paired

OUT = ROOT/'analysis'/'prereg_27b'
FAMILIES = [('gemma3-4b', 'gemma3-27b'), ('medgemma4b', 'medgemma27b')]
V2_RUNS = ROOT/'runs'  # 4B mirror-test runs (*-testpos-flip2)


def cluster_test(values, images, n_boot=5000, n_perm=20000, seed=42):
    """values: per-question differences (any real numbers); returns diff in points with CI and sign-flip p."""
    totals, sizes = {}, {}
    for v, i in zip(values, images):
        totals[i] = totals.get(i, 0.0) + v
        sizes[i] = sizes.get(i, 0) + 1
    s, z = np.array(list(totals.values())), np.array([sizes[k] for k in totals], dtype=float)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(s), [1 / len(s)] * len(s), size=n_boot)
    boot = (w @ s) / (w @ z)
    point = s.sum() / z.sum()
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(s)))
    p = (1 + np.sum(np.abs(flips @ s) / z.sum() >= abs(point) - 1e-12)) / (n_perm + 1)
    return {'diff': 100 * point, 'lo': 100 * float(np.quantile(boot, .025)), 'hi': 100 * float(np.quantile(boot, .975)),
            'p': float(p), 'n': int(z.sum()), 'n_images': len(s)}


def interaction(big, small, x, y):
    """(x - y at 27B) - (x - y at 4B), per question."""
    ids = sorted(set(big[x]) & set(small[x]))
    vals = [(big[x][k][1] - big[y][k][1]) - (small[x][k][1] - small[y][k][1]) for k in ids]
    return cluster_test(vals, [big[x][k][0] for k in ids])


def swap_contrast(big_run, small_run, n_boot=5000, n_perm=20000, seed=42):
    """27B swap rate - 4B swap rate on the same position questions."""
    a = {r['sample_id']: r for r in flip_rows(big_run)}
    b = {r['sample_id']: r for r in flip_rows(small_run)}
    ids = sorted(set(a) & set(b))
    per = {}
    for k in ids:
        for name, r in [('big', a[k]), ('small', b[k])]:
            if r['orig'] and r['flip']:
                d = per.setdefault(a[k]['image'], {'big': [0, 0], 'small': [0, 0]})
                d[name][0] += r['orig'] != r['flip']
                d[name][1] += 1
    imgs = list(per)
    arr = np.array([[per[i]['big'][0], per[i]['big'][1], per[i]['small'][0], per[i]['small'][1]] for i in imgs], dtype=float)
    rate = lambda m: m[:, 0].sum() / m[:, 1].sum() - m[:, 2].sum() / m[:, 3].sum()
    point = rate(arr)
    rng = np.random.default_rng(seed)
    boot = [rate(arr[rng.integers(0, len(imgs), len(imgs))]) for _ in range(n_boot)]
    count = 0
    for _ in range(n_perm):
        swap = rng.random(len(imgs)) < .5
        m = arr.copy()
        m[swap] = m[swap][:, [2, 3, 0, 1]]
        count += abs(rate(m)) >= abs(point) - 1e-12
    return {'diff': 100 * point, 'lo': 100 * float(np.quantile(boot, .025)), 'hi': 100 * float(np.quantile(boot, .975)),
            'p': (1 + count) / (n_perm + 1), 'n': int(arr[:, 1].sum() + arr[:, 3].sum()), 'n_images': len(imgs),
            'rate_27b': 100 * arr[:, 0].sum() / arr[:, 1].sum(), 'rate_4b': 100 * arr[:, 2].sum() / arr[:, 3].sum()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, pending = [], []
    cols = {(m, ds): by_strategy(load(m, ds, 'v3h' if '27b' in m else 'v3c')) for f in FAMILIES for m in f for ds in DATASETS}
    for small, big in FAMILIES:
        for ds in DATASETS:
            rows.append({'hypothesis': 'H1', 'model': big, 'dataset': ds, 'contrast': '(S1-S0)27B-(S1-S0)4B',
                         **interaction(cols[big, ds], cols[small, ds], 'S1', 'S0')})
    for _, big in FAMILIES:
        for ds in DATASETS:
            for x in ['S2', 'B3s']:
                rows.append({'hypothesis': 'H2', 'model': big, 'dataset': ds, 'contrast': f'{x}-S1',
                             **paired(cols[big, ds][x], cols[big, ds]['S1'])})
    for ds in DATASETS:
        for s in ['S0', 'S1']:
            rows.append({'hypothesis': 'H3', 'model': 'medgemma27b-gemma3-27b', 'dataset': ds, 'contrast': s,
                         **paired(cols['medgemma27b', ds][s], cols['gemma3-27b', ds][s])})
    for small, big in FAMILIES:
        for ds in ['vqarad', 'slake']:
            b, s = ROOT/'runs'/f'{big}-{ds}-test-v3hpos', V2_RUNS/f'{small}-{ds}-testpos-flip2'
            if (b/'status.json').exists():
                rows.append({'hypothesis': 'H4', 'model': big, 'dataset': ds, 'contrast': 'swap27B-swap4B', **swap_contrast(b, s)})
            else:
                pending.append(f'{big}-{ds}')
    complete = not pending
    if complete:
        holm(rows)
    for r in rows:
        for k in ['diff', 'lo', 'hi', 'rate_27b', 'rate_4b']:
            if k in r:
                r[k] = round(r[k], 1)
        r['p'] = round(r['p'], 5)
        r['p_holm'] = round(r['p_holm'], 5) if complete else 'pending'
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
    with (OUT/'contrasts.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    write_json(OUT/'meta.json', {'family_size_planned': 28, 'computed': len(rows), 'h4_pending': pending})
    for r in rows:
        print(r['hypothesis'], r['model'], r['dataset'], r['contrast'], r['diff'], [r['lo'], r['hi']], 'p', r['p'], 'holm', r['p_holm'])
    print('pending:', pending)


if __name__ == '__main__':
    main()
