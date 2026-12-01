"""F8. Does looking at the annotated target go with a correct answer? SLAKE, B1, last layer.

Reads: results/attention/test_2x2.csv (4B/7B; target-vs-placebo contrast is in the 68 Holm family),
       results/attention/test_2x2_27b.csv (27B, exploratory).
Left: share of questions where the attention inside-ratio (attention share over area share) of the target box exceeds 1, vs the placebo box (target box rotated by 180 degrees).
Right: accuracy when the model looked at the target vs elsewhere, with the difference and its 95% CI.
Writes: figures/out/F08_attention.{pdf,png}
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import common as C
import style as S

S.setup()
att = {}
for f in ('test_2x2.csv', 'test_2x2_27b.csv'):
    for r in C.rows(S.TABLES / 'attention' / f):
        if r['strategy'] == 'S1' and r['layer'] == 'last':
            att[r['model']] = {k: float(v) for k, v in r.items() if k not in ('model', 'strategy', 'layer')}
ypos = C.model_ypos()
HOLM = {r['model']: float(r['p_holm']) < .05 for r in C.rows(S.TABLES / 'v3_4b7b' / 'primary_comparisons_final.csv')
        if r['kind'] == 'attention'}  # 27B rows are exploratory: never marked

fig, (a, b) = plt.subplots(1, 2, figsize=(S.FULL_W, 2.7), sharey=True, gridspec_kw={'wspace': 0.08})
for m in S.MODEL_ORDER:
    r, colour, yy = att[m], S.MODELS[m][3], ypos[m]
    # left: placebo (hollow) -> target (filled)
    a.plot([r['placebo_looked_right_%'], r['looked_right_%']], [yy, yy], color=colour, lw=1.6, zorder=2)
    a.plot(r['placebo_looked_right_%'], yy, marker='D', ms=3.8, mfc='white', mec=colour, mew=1.0, zorder=3)
    a.plot(r['looked_right_%'], yy, marker='D', ms=3.8, mfc=colour, mec=colour, mew=1.0, zorder=3)
    lab = rf"${r['lookright_minus_placebo']:+.1f}$" + (r'$^{*}$' if HOLM.get(m) else '')
    a.text(99, yy - 0.16, lab, ha='right', va='center', fontsize=7.5)
    a.text(99, yy + 0.26, rf"$[{r['lo']:+.1f},\,{r['hi']:+.1f}]$", ha='right', va='center', fontsize=5.6, color=S.GREY)
    # right: accuracy looked elsewhere (hollow) -> looked at target (filled)
    b.plot([r['acc_looked_wrong_%'], r['acc_looked_right_%']], [yy, yy], color=colour, lw=1.6, zorder=2)
    b.plot(r['acc_looked_wrong_%'], yy, marker='o', ms=4.2, mfc='white', mec=colour, mew=1.1, zorder=3)
    b.plot(r['acc_looked_right_%'], yy, marker='o', ms=4.2, mfc=colour, mec=colour, mew=1.1, zorder=3)
    lab = rf"${r['acc_diff']:+.1f}$"
    b.text(99, yy - 0.16, lab, ha='right', va='center', fontsize=7.5)
    b.text(99, yy + 0.26, rf"$[{r['acc_diff_lo']:+.1f},\,{r['acc_diff_hi']:+.1f}]$", ha='right', va='center', fontsize=5.6, color=S.GREY)
for ax, title, xl in ((a, '(a) Where attention is concentrated', r'Questions with attention concentrated in the box (\%)'),
                      (b, '(b) Accuracy by where the model looked', r'Lenient accuracy (\%)')):
    ax.set_title(title)
    ax.set_xlabel(xl, x=0.4)
    ax.set_xlim(5, 100)
    ax.set_xticks([20, 40, 60, 80])
    for g in [20, 40, 60, 80]:
        ax.axvline(g, color=S.LIGHT, lw=0.5, zorder=0)
    ax.spines['bottom'].set_bounds(5, 80)
    ax.tick_params(axis='y', length=0)
    C.tier_separators(ax, ypos)
a.set_yticks([ypos[m] for m in S.MODEL_ORDER])
a.set_yticklabels([S.MODELS[m][0] for m in S.MODEL_ORDER])
a.set_ylim(max(ypos.values()) + 0.6, -0.6)
C.tier_labels(a, ypos, x=-0.62)
a.legend(handles=[Line2D([], [], marker='D', ms=3.8, mfc='white', mec=S.INK, ls='', label='placebo box'),
                  Line2D([], [], marker='D', ms=3.8, mfc=S.INK, mec=S.INK, ls='', label='target box')],
         loc='upper center', bbox_to_anchor=(0.4, -0.2), ncol=2, columnspacing=1.2, handletextpad=0.3)
b.legend(handles=[Line2D([], [], marker='o', ms=4.2, mfc='white', mec=S.INK, ls='', label='looked elsewhere'),
                  Line2D([], [], marker='o', ms=4.2, mfc=S.INK, mec=S.INK, ls='', label='looked at target')],
         loc='upper center', bbox_to_anchor=(0.4, -0.2), ncol=2, columnspacing=1.2, handletextpad=0.3)
S.save(fig, 'F08_attention')
