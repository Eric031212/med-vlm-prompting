"""Independent check of c0n_contrasts.csv: exact-integer resampling (no BLAS matmul), different random seed."""
import csv, sys
import numpy as np
from c0n_control import PAIRS, cells
from v3_test_analysis import DATASETS, holm
def chk(a, b):
    assert set(a) == set(b)
    t, s = {}, {}
    for k in a:
        g = a[k][0]; assert b[k][0] == g
        t[g] = t.get(g, 0) + int(a[k][1]) - int(b[k][1]); s[g] = s.get(g, 0) + 1
    d = np.array(list(t.values()), dtype=np.int64); z = np.array([s[g] for g in t], dtype=np.int64); n = len(a)
    rng = np.random.default_rng(7)
    idx = rng.integers(0, len(d), size=(5000, len(d)))
    boot = d[idx].sum(1) / z[idx].sum(1)
    hit = 0
    for _ in range(20):
        fl = rng.integers(0, 2, size=(1000, len(d)), dtype=np.int64) * 2 - 1
        hit += int((np.abs((fl * d).sum(1)) >= abs(d.sum())).sum())
    return 100 * d.sum() / n, 100 * np.quantile(boot, .025), 100 * np.quantile(boot, .975), (1 + hit) / 20001
rows = list(csv.DictReader(open('../analysis/c0n/c0n_contrasts.csv'))); C = {}
def get(m, d):
    if (m, d) not in C: C[m, d] = cells(m, d)[0]
    return C[m, d]
out = []
for r in rows:
    ds = r['dataset']
    if r['kind'] == 'within': a, b = get(r['model'], ds)[r['a']], get(r['model'], ds)[r['b']]
    else: a, b = get(r['a'], ds)['C0n'], get(r['b'], ds)['C0n']
    p = chk(a, b); out.append({'p': p[3], 'd': p[0], 'lo': p[1], 'hi': p[2], 'r': r})
holm(out)
md = max(abs(o['d'] - float(o['r']['diff'])) for o in out); mc = max(max(abs(o['lo'] - float(o['r']['lo'])), abs(o['hi'] - float(o['r']['hi']))) for o in out)
print('max diff gap', round(md, 3), 'max CI gap', round(mc, 2))
fl = [o for o in out if (o['p_holm'] < .05) != (o['r']['sig'] == 'True')]
print('significance flips', [(o['r']['model'], o['r']['dataset'], o['r']['contrast'], round(o['p_holm'], 3), round(float(o['r']['p_holm']), 3)) for o in fl])
print('sig', sum(o['p_holm'] < .05 for o in out), 'of', len(out))
