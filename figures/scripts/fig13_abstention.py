"""F13. Where the B1 - B0 gain comes from: questions on which B0 answered "uncertain" vs questions it answered.

Reads: results/abstention/decomposition_test.csv (descriptive; abstention rule frozen on dev).
The causal 2x2 control (format rule x abstention sentence) is a separate experiment.
Writes: figures/out/F13_abstention_decomposition.{pdf,png}
"""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import common as C
import style as S

S.setup()
dec = {(r['model'], r['dataset']): r for r in C.rows(S.TABLES / 'abstention' / 'decomposition_test.csv')}
ypos = C.model_ypos()
XR = 41.0

fig, axes = plt.subplots(1, 3, figsize=(S.FULL_W, 2.75), sharey=True, sharex=True, gridspec_kw={'wspace': 0.07})
for ax, (ds, ds_name) in zip(axes, S.DATASETS.items()):
    ax.axvline(0, color=S.INK, lw=0.6, zorder=3)
    for m in S.MODEL_ORDER:
        r = dec[m, ds]
        colour = S.MODELS[m][3]
        a, b = float(r['from_S0_abstained']), float(r['from_S0_answered'])
        yy = ypos[m]
        # stack parts of the same sign outward from zero
        left = {1: 0.0, -1: 0.0}
        for val, kw in ((a, dict(facecolor=colour, edgecolor=colour, hatch='////', alpha=0.45)),
                        (b, dict(facecolor=colour, edgecolor=colour))):
            sgn = 1 if val >= 0 else -1
            ax.barh(yy, val, left=left[sgn], height=0.56, linewidth=0.5, zorder=2, **kw)
            left[sgn] += val
        ax.text(XR, yy, rf"${float(r['S0_abstain_pct']):.0f}\%$", ha='right', va='center', fontsize=6.8)
    ax.set_title(ds_name)
    ax.set_xlim(-5, XR + 1)
    ax.set_xticks([0, 10, 20, 30])
    for g in [10, 20, 30]:
        ax.axvline(g, color=S.LIGHT, lw=0.5, zorder=0)
    ax.spines['bottom'].set_bounds(-5, 30)
    ax.tick_params(axis='y', length=0)
    ax.text(XR, -0.78, 'B0 abstains', ha='right', va='center', fontsize=6.4, color=S.GREY)
    C.tier_separators(ax, ypos)
axes[1].set_xlabel(r'B1 $-$ B0 in lenient accuracy (points), split by what B0 did on the question')
axes[0].set_yticks([ypos[m] for m in S.MODEL_ORDER])
axes[0].set_yticklabels([S.MODELS[m][0] for m in S.MODEL_ORDER])
axes[0].set_ylim(max(ypos.values()) + 0.6, -1.05)
C.tier_labels(axes[0], ypos)

handles = [Patch(facecolor=S.GREY, edgecolor=S.GREY, hatch='////', alpha=0.45, label='B0 answered ``uncertain"'),
           Patch(facecolor=S.GREY, edgecolor=S.GREY, label='B0 gave an answer')]
fig.legend(handles=handles, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.1), columnspacing=1.6, handletextpad=0.5)
S.save(fig, 'F13_abstention_decomposition')
