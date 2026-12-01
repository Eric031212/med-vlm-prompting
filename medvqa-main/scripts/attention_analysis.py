"""Attention sink rule (chosen on dev) and the looked right/wrong x answered right/wrong table (SLAKE test).

`select` compares candidate sink rules on dev without using answers or accuracy: each rule should separate the
true target from a placebo target (the same boxes rotated by 180 degrees). The criterion is the mean AUC of
true vs placebo inside ratio over the dev heatmaps of all models; ties within 0.005 go to the simpler rule.
`test` applies the frozen rule. "Looked right" = inside ratio > 1 (fixed in attention.py before any test data).

  python scripts/attention_analysis.py select
  python scripts/attention_analysis.py test
  python scripts/attention_analysis.py test27   # exploratory, 27B, same frozen rule
"""
import argparse
import collections
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from attention import boxes_for, cell_coverage  # noqa: E402
from common import PROJECT, ROOT, now, read_json, read_jsonl, write_json  # noqa: E402

OUT = ROOT/'analysis'/'attention'
RULES = ['raw', 'drop_top1', 'drop_top3', 'clip_p99']  # simplest first
DEV = {'gemma3-4b': ['S1', 'S2'], 'medgemma4b': ['S1'], 'qwen25vl7b': ['S1', 'S2'], 'huatuo7b': ['S1'], 'lingshu7b': ['S1']}


def apply_rule(grid, rule):
    """Returns (attention array, mask of the cells kept)."""
    g = np.array(grid, dtype=float)
    keep = np.ones(g.shape, dtype=bool)
    if rule.startswith('drop_top'):
        k = int(rule[-1])
        keep.flat[np.argsort(g, axis=None)[-k:]] = False
    elif rule == 'clip_p99':
        g = np.minimum(g, np.quantile(g, .99))
    elif rule != 'raw':
        raise ValueError(rule)
    return g, keep


def ratio(g, keep, cov):
    """Attention mass in the region / area fraction of the region, over the kept cells only."""
    total = (g * keep).sum()
    area = (cov * keep).sum() / keep.sum()
    if total <= 0 or area <= 0:
        return None
    return float((g * keep * cov).sum() / total / area)


def records(attn_name, layer='last'):
    """Yield (row, grid, coverage, placebo coverage) for one attention folder."""
    folder = ROOT/'attention'/attn_name
    inputs = {r['sample_id']: r for r in read_jsonl(ROOT/'data'/'slake'/'inputs.jsonl')}
    for row in read_jsonl(folder/'rows.jsonl'):
        path = folder/'maps'/(row['sample_id'] + '.json')
        if 'error' in row or not path.exists():
            continue
        m = read_json(path)
        rec = inputs[row['sample_id']]
        dets = read_json(PROJECT/Path(rec['image_path']).parent/'detection.json')
        gh, gw = m['grid_shape']
        cov = np.array(cell_coverage(boxes_for(row['target_labels'], dets), gh, gw, *m['image_size']))
        yield row, rec, m['maps'][layer]['grid'], cov, cov[::-1, ::-1]


def auc(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.mean((a[:, None] > b[None, :]) + .5 * (a[:, None] == b[None, :])))


def select():
    table = {}
    for model, strategies in DEV.items():
        for s in strategies:
            name = f'{model}-slake-dev-v3b__{s}'
            items = list(records(name))
            tops = [float(np.max(g) / np.sum(g)) for _, _, g, _, _ in items]
            res = {'n': len(items), 'median_top_cell_share': float(np.median(tops))}
            for rule in RULES:
                t, p = [], []
                for _, _, g, cov, pc in items:
                    a, keep = apply_rule(g, rule)
                    rt, rp = ratio(a, keep, cov), ratio(a, keep, pc)
                    if rt is not None and rp is not None:
                        t.append(rt)
                        p.append(rp)
                res[rule] = {'auc_true_vs_placebo': auc(t, p), 'looked_right': float(np.mean(np.array(t) > 1)),
                             'placebo_looked_right': float(np.mean(np.array(p) > 1)), 'n_valid': len(t)}
            table[name] = res
    means = {r: float(np.mean([v[r]['auc_true_vs_placebo'] for v in table.values()])) for r in RULES}
    best = max(means.values())
    chosen = next(r for r in RULES if means[r] >= best - .005)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT/'sink_rule.json', {'rule': chosen, 'mean_auc': means, 'per_run': table, 'layer': 'last',
                                      'criterion': 'mean AUC true vs 180-degree placebo on dev, no answers used; '
                                                   'ties within 0.005 go to the simpler rule',
                                      'chosen_at': now(), 'signed_by': 'AI-assisted review (not a human inspection)'})
    print('mean AUC', {k: round(v, 3) for k, v in means.items()}, '-> chosen', chosen)
    for name, v in table.items():
        print(name, 'top cell', round(v['median_top_cell_share'], 3),
              {r: (round(v[r]['auc_true_vs_placebo'], 2), round(v[r]['looked_right'], 2)) for r in RULES})


def cluster_boot(images, values, n=5000, seed=42):
    """Percentile CI of the mean of `values` (None entries are absent), resampling images."""
    per = collections.defaultdict(list)
    for i, v in zip(images, values):
        per[i].append(v)
    groups = list(per.values())
    sums = np.array([sum(g) for g in groups], dtype=float)
    sizes = np.array([len(g) for g in groups], dtype=float)
    w = np.random.default_rng(seed).multinomial(len(groups), [1 / len(groups)] * len(groups), size=n)
    b = (w @ sums) / (w @ sizes)
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))


TEST_4B7B = [('gemma3-4b', 'S1'), ('gemma3-4b', 'S2'), ('medgemma4b', 'S1'), ('qwen25vl7b', 'S1'),
             ('qwen25vl7b', 'S2'), ('huatuo7b', 'S1'), ('lingshu7b', 'S1')]
TEST_27B = [('gemma3-27b', 'S1'), ('medgemma27b', 'S1')]


def test(pairs=TEST_4B7B, tag='v3c', suffix=''):
    """suffix='' writes the pre-registered 4B/7B files; test27 (exploratory, added 2026-11-16) applies the same
    frozen rule, unchanged, to the 27B SLAKE S1 heatmaps and writes *_27b files. No 27B dev heatmaps exist, so the
    rule was not re-selected for 27B."""
    from v3_test_analysis import paired
    rule = read_json(OUT/'sink_rule.json')['rule']
    rows_out, detail = [], []
    for model, strategy in pairs:
        run = f'{model}-slake-test-{tag}'
        scored = {r['sample_id']: r for r in read_jsonl(ROOT/'judge'/'runs'/run/'scored.jsonl') if r['strategy'] == strategy}
        for layer in ['last', 'last4']:
            items = []
            for row, rec, g, cov, pc in records(f'{run}__{strategy}', layer):
                a, keep = apply_rule(g, rule)
                rt, rp = ratio(a, keep, cov), ratio(a, keep, pc)
                if rt is None or rp is None:
                    continue
                items.append({'sample_id': row['sample_id'], 'image': rec['image_id'], 'rule': row['target_rule'],
                              'looked': rt > 1, 'placebo': rp > 1, 'correct': bool(scored[row['sample_id']]['lenient'])})
            n = len(items)
            lr = [i for i in items if i['looked']]
            lw = [i for i in items if not i['looked']]
            err = [i for i in items if not i['correct']]
            acc_lr, acc_lw = np.mean([i['correct'] for i in lr]), np.mean([i['correct'] for i in lw])
            # Sign-flip test on the look-right rate against the placebo (paired, image clusters).
            pl = paired({i['sample_id']: (i['image'], i['looked']) for i in items},
                        {i['sample_id']: (i['image'], i['placebo']) for i in items})
            # Accuracy difference, image bootstrap of within-group means.
            rng = np.random.default_rng(42)
            imgs = sorted({i['image'] for i in items})
            per = {k: [i for i in items if i['image'] == k] for k in imgs}
            boots = []
            for _ in range(5000):
                pick = [x for k in rng.choice(len(imgs), len(imgs)) for x in per[imgs[k]]]
                a1 = [x['correct'] for x in pick if x['looked']]
                a2 = [x['correct'] for x in pick if not x['looked']]
                if a1 and a2:
                    boots.append(np.mean(a1) - np.mean(a2))
            lo, hi = np.quantile(boots, [.025, .975])
            share = len([i for i in err if not i['looked']]) / len(err)
            share_ci = cluster_boot([i['image'] for i in err], [not i['looked'] for i in err])
            placebo_share = len([i for i in err if not i['placebo']]) / len(err)
            rows_out.append({
                'model': model, 'strategy': strategy, 'layer': layer, 'n': n, 'n_images': len(imgs),
                'looked_right_%': round(100 * len(lr) / n, 1), 'placebo_looked_right_%': round(100 * np.mean([i['placebo'] for i in items]), 1),
                'lookright_minus_placebo': round(pl['diff'], 1), 'lo': round(pl['lo'], 1), 'hi': round(pl['hi'], 1), 'p': round(pl['p'], 5),
                'LR_AR': sum(i['looked'] and i['correct'] for i in items), 'LR_AW': sum(i['looked'] and not i['correct'] for i in items),
                'LW_AR': sum(not i['looked'] and i['correct'] for i in items), 'LW_AW': sum(not i['looked'] and not i['correct'] for i in items),
                'acc_looked_right_%': round(100 * acc_lr, 1), 'acc_looked_wrong_%': round(100 * acc_lw, 1),
                'acc_diff': round(100 * (acc_lr - acc_lw), 1), 'acc_diff_lo': round(100 * lo, 1), 'acc_diff_hi': round(100 * hi, 1),
                'errors_looked_wrong_%': round(100 * share, 1), 'share_lo': round(100 * share_ci[0], 1), 'share_hi': round(100 * share_ci[1], 1),
                'errors_placebo_wrong_%': round(100 * placebo_share, 1)})
            if layer == 'last':
                for i in items:
                    detail.append(dict(i, model=model, strategy=strategy))
    with (OUT/f'test_2x2{suffix}.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    write_json(OUT/f'test_detail{suffix}.json', {'rule': rule, 'items': detail})
    for r in rows_out:
        print(r)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['select', 'test', 'test27'])
    {'select': select, 'test': test,
     'test27': lambda: test(TEST_27B, 'v3h', '_27b')}[ap.parse_args().cmd]()
