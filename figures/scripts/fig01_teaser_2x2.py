"""F1 (teaser). Abstention x format control: what removing the "uncertain" option buys (A0) vs what the format rule buys (F0).

A0 = B0n - B0 (delete the sentence, no format rule); F0 = B1 - B0n (add the format rule, no option on either side).
A0 + F0 = B1 - B0 exactly, shown as a grey tick.
Reads: results/abstention/prereg_2x2_contrasts.csv (pre-registered, Holm over 129),
       results/abstention/prereg_2x2_cells.csv (cell accuracy, abstention rate under B0).
Writes: figures/out/F01_teaser_2x2.{pdf,png}
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import common as C
import style as S

S.setup()
con = {(r['model'], r['dataset'], r['contrast']): r
       for r in C.rows(S.TABLES / 'abstention' / 'prereg_2x2_contrasts.csv') if r['kind'] == 'within'}
cel = {(r['model'], r['dataset'], r['cell']): r for r in C.rows(S.TABLES / 'abstention' / 'prereg_2x2_cells.csv')}
ypos = C.model_ypos()
OFF = {'A0': -0.2, 'F0': 0.2}
MK = {'A0': 'D', 'F0': 'o'}
XR = 38.5

fig, axes = plt.subplots(1, 3, figsize=(S.FULL_W, 2.75), sharey=True, sharex=True, gridspec_kw={'wspace': 0.07})
for ax, (ds, ds_name) in zip(axes, S.DATASETS.items()):
    ax.axvline(0, color=S.INK, lw=0.6, zorder=1)
    for m in S.MODEL_ORDER:
        colour = S.MODELS[m][3]
        total = float(cel[m, ds, 'B1']['acc']) - float(cel[m, ds, 'B0']['acc'])
        ax.plot([total, total], [ypos[m] - 0.38, ypos[m] + 0.38], color=S.GREY, lw=1.3, zorder=1.5,
                solid_capstyle='butt')
        for c in ('A0', 'F0'):
            r = con[m, ds, c]
            d, lo, hi, sig = float(r['diff']), float(r['lo']), float(r['hi']), float(r['p_holm']) < .05
            yy = ypos[m] + OFF[c]
            ax.plot([lo, hi], [yy, yy], color=colour, lw=1.1, zorder=2)
            ax.plot(d, yy, marker=MK[c], ms=4.2 if c == 'A0' else 4.4, mfc=colour if sig else 'white', mec=colour,
                    mew=1.0, zorder=3)
        ax.text(XR, ypos[m], rf"${float(cel[m, ds, 'B0']['abstain_pct']):.0f}\%$", ha='right', va='center',
                fontsize=6.8)
    ax.set_title(ds_name)
    ax.set_xlim(-10, XR + 1)
    ax.set_xticks([0, 10, 20, 30])
    for g in [10, 20, 30]:
        ax.axvline(g, color=S.LIGHT, lw=0.5, zorder=0)
    ax.spines['bottom'].set_bounds(-10, 30)
    ax.tick_params(axis='y', length=0)
    ax.text(XR, -0.78, 'B0 abstains', ha='right', va='center', fontsize=6.4, color=S.GREY)
    C.tier_separators(ax, ypos)
axes[1].set_xlabel(r'Change in lenient accuracy (points)')
axes[0].set_yticks([ypos[m] for m in S.MODEL_ORDER])
axes[0].set_yticklabels([S.MODELS[m][0] for m in S.MODEL_ORDER])
axes[0].set_ylim(max(ypos.values()) + 0.6, -1.05)
C.tier_labels(axes[0], ypos)

handles = [Line2D([], [], marker='D', ms=4.2, mfc=S.INK, mec=S.INK, ls='-', lw=1.1, color=S.INK,
                  label='A0: remove the ``uncertain" option'),
           Line2D([], [], marker='o', ms=4.4, mfc=S.INK, mec=S.INK, ls='-', lw=1.1, color=S.INK,
                  label='F0: add the short-answer rule'),
           Line2D([], [], marker='|', ms=7, mew=1.3, color=S.GREY, ls='none', label=r'B1 $-$ B0 (their sum)'),
           Line2D([], [], marker='o', ms=4.4, mfc='white', mec=S.INK, ls='none', label='open: not significant (Holm)')]
fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.09), columnspacing=1.3,
           handletextpad=0.4)
S.save(fig, 'F01_teaser_2x2')
