"""Attention guidance on SLAKE test_guided: G_target, G_placebo and S1 (from -test-v3c) on the same questions, lenient.

Exploratory: guidance was not in the pre-registered Holm family; Holm here covers only these 10 contrasts.
Subgroups use the frozen sink rule's looked right / wrong under S1 (analysis/attention/test_detail.json).
"""
import csv

from common import ROOT, read_json, read_jsonl
from v3_test_analysis import MODELS, by_strategy, holm, paired

OUT = ROOT/'analysis'/'guidance'
OUT.mkdir(parents=True, exist_ok=True)
detail = read_json(ROOT/'analysis'/'attention'/'test_detail.json')['items']
rows, subs = [], []
for m in MODELS:
    G = by_strategy(read_jsonl(ROOT/'judge'/'runs'/f'{m}-slake-test-v3g'/'scored.jsonl'))
    B = by_strategy(read_jsonl(ROOT/'judge'/'runs'/f'{m}-slake-test-v3c'/'scored.jsonl'))
    ids = set(G['G_target'])
    S1 = {k: v for k, v in B['S1'].items() if k in ids}
    acc = {'S1': S1, 'target': G['G_target'], 'placebo': G['G_placebo']}
    base = {f'{k}_%': round(100 * sum(c for _, c in v.values()) / len(v), 1) for k, v in acc.items()}
    for name, a, b in [('target-placebo', G['G_target'], G['G_placebo']), ('target-S1', G['G_target'], S1)]:
        rows.append({'model': m, 'contrast': name, **base, **paired(a, b)})
    looked = {i['sample_id']: i['looked'] for i in detail if i['model'] == m and i['strategy'] == 'S1'}
    for label, flag in [('looked_right', True), ('looked_wrong', False)]:
        keep = [k for k in ids if looked.get(k) is flag]
        f = lambda c: {k: c[k] for k in keep}
        d = paired(f(G['G_target']), f(G['G_placebo']))
        subs.append({'model': m, 'group': label, 'n': len(keep), 'S1_%': round(100 * sum(S1[k][1] for k in keep) / len(keep), 1),
                     'target_%': round(100 * sum(G['G_target'][k][1] for k in keep) / len(keep), 1),
                     'placebo_%': round(100 * sum(G['G_placebo'][k][1] for k in keep) / len(keep), 1),
                     'target-placebo': round(d['diff'], 1), 'lo': round(d['lo'], 1), 'hi': round(d['hi'], 1)})
holm(rows)
for r in rows:
    for k in ['diff', 'lo', 'hi']:
        r[k] = round(r[k], 1)
    r['p'], r['p_holm'] = round(r['p'], 4), round(r['p_holm'], 4)
for name, data in [('comparisons.csv', rows), ('by_looked.csv', subs)]:
    with (OUT/name).open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    for r in data:
        print(*r.values(), sep=' | ')
