"""F4. Text before the answer: B2 (CoT) - B1 and B3s (self-guide) - B1, lenient accuracy, all tiers.

Reads: results/v3_4b7b/primary_comparisons_final.csv (68-contrast Holm family),
       results/v3_27b/contrasts.csv (H2, pre-registered 28-contrast family).
MedGemma 27B CoT under the pre-registered re-parse: figures/data/reparse_contrast.csv
(written by compute_reparse_contrast.py from the scored re-parse runs).
Writes: figures/out/F04_reasoning_forest.{pdf,png}
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import common as C
import style as S

S.setup()
con = C.within_contrasts()
REPARSE = {r['dataset']: (float(r['diff']), float(r['lo']), float(r['hi']))
           for r in C.rows(S.ROOT / 'results' / 'derived' / 'reparse_contrast.csv')}
ypos = C.model_ypos()
OFF = {'S2-S1': -0.2, 'B3s-S1': 0.2}
MK = {'S2-S1': 'o', 'B3s-S1': 's'}

fig, axes = plt.subplots(1, 3, figsize=(S.FULL_W, 2.7), sharey=True, sharex=True, gridspec_kw={'wspace': 0.07})
for ax, (ds, ds_name) in zip(axes, S.DATASETS.items()):
    ax.axvline(0, color=S.INK, lw=0.6, zorder=1)
    for m in S.MODEL_ORDER:
        colour = S.MODELS[m][3]
        for c in ('S2-S1', 'B3s-S1'):
            d, lo, hi, sig = con[m, ds, c]
            yy = ypos[m] + OFF[c]
            ax.plot([lo, hi], [yy, yy], color=colour, lw=1.1, zorder=2)
            ax.plot(d, yy, marker=MK[c], ms=4.4, mfc=colour if sig else 'white', mec=colour, mew=1.0, zorder=3)
        if m == 'medgemma27b':
            d, lo, hi = REPARSE[ds]
            yy = ypos[m] - 0.47
            ax.plot([lo, hi], [yy, yy], color=S.GREY, lw=0.9, ls=(0, (2, 1.2)), zorder=2)
            ax.plot(d, yy, marker='o', ms=3.6, mfc='white', mec=S.GREY, mew=0.9, zorder=3)
    ax.set_title(ds_name)
    ax.set_xlim(-19, 9)
    ax.set_xticks([-15, -10, -5, 0, 5])
    for g in [-15, -10, -5, 5]:
        ax.axvline(g, color=S.LIGHT, lw=0.5, zorder=0)
    ax.tick_params(axis='y', length=0)
    C.tier_separators(ax, ypos)
axes[1].set_xlabel(r'Difference from B1 in lenient accuracy (points); left of 0 = worse than B1')
axes[0].set_yticks([ypos[m] for m in S.MODEL_ORDER])
axes[0].set_yticklabels([S.MODELS[m][0] for m in S.MODEL_ORDER])
axes[0].set_ylim(max(ypos.values()) + 0.6, -0.75)
C.tier_labels(axes[0], ypos)

handles = [Line2D([], [], marker='o', ms=4.4, mfc=S.INK, mec=S.INK, ls='-', lw=1.1, color=S.INK, label='B2 CoT $-$ B1'),
           Line2D([], [], marker='s', ms=4.4, mfc=S.INK, mec=S.INK, ls='-', lw=1.1, color=S.INK, label='B3s self-guide $-$ B1'),
           Line2D([], [], marker='o', ms=4.4, mfc='white', mec=S.INK, ls='', label='not significant after Holm'),
           Line2D([], [], marker='o', ms=3.6, mfc='white', mec=S.GREY, ls=(0, (2, 1.2)), lw=0.9, color=S.GREY,
                  label='B2 $-$ B1, re-parsed')]
fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.1), columnspacing=1.2, handletextpad=0.5)
S.save(fig, 'F04_reasoning_forest')
