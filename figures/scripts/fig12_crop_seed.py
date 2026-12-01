"""F12. Appendix: (a) oracle crop of the annotated region vs a placebo crop (SLAKE); (b) seed spread of B1 and B2.

Reads: results/guidance/comparisons.csv (exploratory, own 10-contrast Holm),
       results/v3_4b7b/seed_spread.csv.
Writes: figures/out/F12a_oracle_crop.{pdf,png}, figures/out/F12b_seed_spread.{pdf,png}
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import common as C
import style as S

S.setup()
models = [m for m in S.MODEL_ORDER if S.MODELS[m][1] != '27B']
ypos = C.model_ypos(models)

# (a) oracle crop
g = {r['model']: r for r in C.rows(S.TABLES / 'guidance' / 'comparisons.csv') if r['contrast'] == 'target-placebo'}
fig, ax = plt.subplots(figsize=(S.COL_W + 0.9, 2.0))
for m in models:
    r, colour, yy = g[m], S.MODELS[m][3], ypos[m]
    xs = [float(r['S1_%']), float(r['placebo_%']), float(r['target_%'])]
    ax.plot([min(xs), max(xs)], [yy, yy], color=S.LIGHT, lw=1.2, zorder=1)
    ax.plot(xs[0], yy, marker='|', ms=7, mew=1.2, color=S.INK, ls='', zorder=3)
    ax.plot(xs[1], yy, marker='o', ms=4.2, mfc='white', mec=colour, mew=1.1, ls='', zorder=3)
    ax.plot(xs[2], yy, marker='o', ms=4.2, mfc=colour, mec=colour, mew=1.1, ls='', zorder=4)
    ax.text(71, yy - 0.16, rf"${float(r['diff']):+.1f}$", ha='right', va='center', fontsize=7.5)
    ax.text(71, yy + 0.26, rf"$[{float(r['lo']):+.1f},\,{float(r['hi']):+.1f}]$", ha='right', va='center', fontsize=5.6, color=S.GREY)
ax.text(71, -0.75, r'target $-$ placebo', ha='right', va='center', fontsize=6.4, color=S.GREY)
ax.set_xlim(28, 72)
ax.set_xticks([30, 40, 50])
ax.spines['bottom'].set_bounds(28, 58)
ax.set_xlabel(r'Lenient accuracy (\%), SLAKE questions with a target box', x=0.4)
ax.set_yticks([ypos[m] for m in models])
ax.set_yticklabels([S.MODELS[m][0] for m in models])
ax.set_ylim(max(ypos.values()) + 0.6, -1.0)
ax.tick_params(axis='y', length=0)
ax.legend(handles=[Line2D([], [], marker='|', ms=7, mew=1.2, color=S.INK, ls='', label='B1, full image only'),
                   Line2D([], [], marker='o', ms=4.2, mfc='white', mec=S.INK, ls='', label='+ placebo crop'),
                   Line2D([], [], marker='o', ms=4.2, mfc=S.INK, mec=S.INK, ls='', label='+ target crop')],
          loc='upper center', bbox_to_anchor=(0.35, -0.24), ncol=3, columnspacing=1.0, handletextpad=0.3)
S.save(fig, 'F12a_oracle_crop')

# (b) seed spread
sp = {(r['model'], r['dataset'], r['strategy']): r for r in C.rows(S.TABLES / 'v3_4b7b' / 'seed_spread.csv')}
fig, axes = plt.subplots(1, 3, figsize=(S.FULL_W, 2.2), sharey=True, sharex=True, gridspec_kw={'wspace': 0.07})
for ax, (ds, ds_name) in zip(axes, S.DATASETS.items()):
    for m in models:
        colour = S.MODELS[m][3]
        for s, off in (('S1', -0.2), ('S2', 0.2)):
            r = sp.get((m, ds, s))
            if not r:
                continue
            yy = ypos[m] + off
            ax.plot([float(r['seed_min']), float(r['seed_max'])], [yy, yy], color=colour, lw=3.2,
                    alpha=1.0 if s == 'S1' else 0.4, solid_capstyle='butt', zorder=2)
            ax.plot(float(r['greedy']), yy, marker='x', ms=3.4, mec=S.INK, mew=0.8, ls='', zorder=4)
    ax.set_title(ds_name)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0)
    C.tier_separators(ax, ypos)
axes[1].set_xlabel(r'Lenient accuracy (\%)')
axes[0].set_yticks([ypos[m] for m in models])
axes[0].set_yticklabels([S.MODELS[m][0] for m in models])
axes[0].set_ylim(max(ypos.values()) + 0.6, -0.6)
C.tier_labels(axes[0], ypos)
fig.legend(handles=[Line2D([], [], color=S.GREY, lw=3.2, label='B1, range over 3 sampling seeds'),
                    Line2D([], [], color=S.GREY, lw=3.2, alpha=0.4, label='B2 CoT, range over 3 sampling seeds'),
                    Line2D([], [], color=S.INK, marker='x', ms=3.4, mew=0.8, ls='', label='greedy decoding')],
           loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.14), columnspacing=1.2, handletextpad=0.5)
S.save(fig, 'F12b_seed_spread')
