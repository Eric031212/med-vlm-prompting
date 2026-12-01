"""Helpers shared by the data figures: table loaders and row layout."""
import csv

import style as S


def rows(path):
    return list(csv.DictReader(open(path)))


def model_ypos(models=None, gap=0.55):
    """Row positions top -> bottom with a gap between tiers."""
    models = models or S.MODEL_ORDER
    ypos, y, prev = {}, 0.0, None
    for m in models:
        tier = S.MODELS[m][1]
        if prev and tier != prev:
            y += gap
        ypos[m] = y
        y += 1
        prev = tier
    return ypos


def tier_labels(ax, ypos, x=-1.02, models=None):
    models = models or list(ypos)
    tiers = {}
    for m in models:
        tiers.setdefault(S.MODELS[m][1], []).append(m)
    for tier, ms in tiers.items():
        mid = sum(ypos[m] for m in ms) / len(ms)
        ax.text(x, mid, rf'\textbf{{{tier}}}', transform=ax.get_yaxis_transform(), ha='center', va='center',
                fontsize=8, rotation=90, color=S.GREY)


def tier_separators(ax, ypos):
    prev = None
    for m, y in ypos.items():
        tier = S.MODELS[m][1]
        if prev and tier != prev:
            ax.axhline(y - 0.78, color=S.LIGHT, lw=0.6, zorder=1)
        prev = tier


def within_contrasts():
    """(model, dataset, contrast) -> (diff, lo, hi, holm_significant). 4B/7B: 68 family; 27B: pre-registered 28 family."""
    out = {}
    for r in rows(S.TABLES / 'v3_4b7b' / 'primary_comparisons_final.csv'):
        if r['kind'] == 'within':
            out[r['model'], r['dataset'], r['contrast']] = (float(r['diff']), float(r['lo']), float(r['hi']),
                                                            float(r['p_holm']) < .05)
    # 2026-11-16 re-run on the current judge file (results/v3_4b7b/rerun_2026-11-16/README.md):
    # only this cell changed; Holm p = .049 in the 68-contrast family.
    out['medgemma4b', 'slake', 'B3s-S1'] = (-4.1, -6.4, -1.9, True)
    for r in rows(S.TABLES / 'v3_27b' / 'contrasts.csv'):
        if r['hypothesis'] == 'H2':
            out[r['model'], r['dataset'], r['contrast']] = (float(r['diff']), float(r['lo']), float(r['hi']),
                                                            float(r['p_holm']) < .05)
    return out
