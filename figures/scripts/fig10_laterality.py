"""F10. Mirror test: how often the left/right answer swaps when the image is flipped, 4B -> 27B.

Reads: results/v3_27b/contrasts.csv (H4 rows: rate_4b, rate_27b, diff, CI, Holm p).
A model that reads the side from the image should swap its answer (rate near 100%).
Writes: figures/out/F10_laterality.{pdf,png}
"""
import matplotlib.pyplot as plt

import common as C
import style as S

S.setup()
h4 = {(r['model'], r['dataset']): r for r in C.rows(S.TABLES / 'v3_27b' / 'contrasts.csv') if r['hypothesis'] == 'H4'}
FAM = {'gemma3-27b': ('Gemma 3', '#7FB8DE'), 'medgemma27b': ('MedGemma', '#0072B2')}

fig, axes = plt.subplots(1, 2, figsize=(S.COL_W + 0.5, 2.3), sharey=True, gridspec_kw={'wspace': 0.12})
for ax, ds in zip(axes, ('slake', 'vqarad')):
    for m, (fam, colour) in FAM.items():
        r = h4[m, ds]
        y0, y1 = float(r['rate_4b']), float(r['rate_27b'])
        sig = float(r['p_holm']) < .05
        ax.plot([0, 1], [y0, y1], color=colour, lw=1.6, marker='o', ms=4.5, mfc=colour, mec=colour,
                ls='-' if sig else (0, (3, 1.5)))
        ax.text(-0.08, y0, rf'${y0:.0f}$', ha='right', va='center', fontsize=7)
        ax.text(1.08, y1, rf'${y1:.0f}$', ha='left', va='center', fontsize=7)
    ax.set_title(f"{S.DATASETS[ds]} ($n$ = {h4['gemma3-27b', ds]['n']}/{h4['medgemma27b', ds]['n']})", fontsize=8)
    ax.set_xlim(-0.4, 1.4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['4B', '27B'])
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
axes[0].set_ylabel(r'Answers that swap side (\%)')
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=c, lw=1.6, marker='o', ms=4.5, label=f) for f, c in FAM.values()] +
           [Line2D([], [], color=S.GREY, lw=1.4, label='significant (Holm)'),
            Line2D([], [], color=S.GREY, lw=1.4, ls=(0, (3, 1.5)), label='not significant')],
           loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.2), columnspacing=1.2, handletextpad=0.5)
S.save(fig, 'F10_laterality')
