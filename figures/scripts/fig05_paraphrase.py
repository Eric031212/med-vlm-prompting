"""F5. Sensitivity to prompt wording: accuracy range over 10 paraphrases of B1 (P1) and of B2 CoT (P2).

Reads: results/v3_4b7b/paraphrase_range.csv, results/p2_4b/paraphrase_range_4b_p2.csv.
Exploratory (not in a Holm family). 27B models have no paraphrase runs.
Writes: figures/out/F05_paraphrase.{pdf,png}
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import common as C
import style as S

S.setup()
rng = {}
for r in C.rows(S.TABLES / 'v3_4b7b' / 'paraphrase_range.csv') + C.rows(S.TABLES / 'p2_4b' / 'paraphrase_range_4b_p2.csv'):
    rng[r['model'], r['dataset'], r['branch']] = tuple(float(r[k]) for k in ('original', 'min', 'median', 'max', 'range'))

models = [m for m in S.MODEL_ORDER if S.MODELS[m][1] != '27B']
ypos = C.model_ypos(models)
OFF = {'P1': -0.2, 'P2': 0.2}
XR = 96.0

fig, axes = plt.subplots(1, 3, figsize=(S.FULL_W, 2.45), sharey=True, sharex=True, gridspec_kw={'wspace': 0.07})
for ax, (ds, ds_name) in zip(axes, S.DATASETS.items()):
    for m in models:
        colour = S.MODELS[m][3]
        for b in ('P1', 'P2'):
            orig, lo, med, hi, span = rng[m, ds, b]
            yy = ypos[m] + OFF[b]
            if b == 'P1':
                ax.plot([lo, hi], [yy, yy], color=colour, lw=3.4, solid_capstyle='butt', zorder=2)
            else:
                ax.plot([lo, hi], [yy, yy], color=colour, lw=3.4, solid_capstyle='butt', alpha=0.38, zorder=2)
                ax.plot([lo, lo], [yy - 0.13, yy + 0.13], color=colour, lw=0.8, zorder=2)
                ax.plot([hi, hi], [yy - 0.13, yy + 0.13], color=colour, lw=0.8, zorder=2)
            ax.plot([med, med], [yy - 0.17, yy + 0.17], color=S.INK, lw=0.9, zorder=3)
            ax.plot(orig, yy, marker='x', ms=3.4, mec=S.INK, mew=0.8, ls='', zorder=4)
            ax.text(XR, yy, rf'${span:.1f}$', ha='right', va='center', fontsize=6.6,
                    color=S.INK if b == 'P1' else S.NEG if span > 20 else S.INK)
    ax.set_title(ds_name)
    ax.set_xlim(-3, XR + 1)
    ax.set_xticks([0, 20, 40, 60, 80])
    for g in [0, 20, 40, 60, 80]:
        ax.axvline(g, color=S.LIGHT, lw=0.5, zorder=0)
    ax.spines['bottom'].set_bounds(-3, 82)
    ax.tick_params(axis='y', length=0)
    ax.text(XR, -0.72, 'range', ha='right', va='center', fontsize=6.4, color=S.GREY)
    C.tier_separators(ax, ypos)
axes[1].set_xlabel(r'Lenient accuracy (\%) over 10 prompt wordings')
axes[0].set_yticks([ypos[m] for m in models])
axes[0].set_yticklabels([S.MODELS[m][0] for m in models])
axes[0].set_ylim(max(ypos.values()) + 0.6, -1.0)
C.tier_labels(axes[0], ypos)

handles = [Line2D([], [], color=S.GREY, lw=3.4, label='B1 wordings (P1), min--max'),
           Line2D([], [], color=S.GREY, lw=3.4, alpha=0.38, label='CoT wordings (P2), min--max'),
           Line2D([], [], color=S.INK, marker='|', ms=6, mew=0.9, ls='', label='median'),
           Line2D([], [], color=S.INK, marker='x', ms=3.4, mew=0.8, ls='', label='original prompt')]
fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.16), columnspacing=1.2, handletextpad=0.5)
S.save(fig, 'F05_paraphrase')
