"""F3. The four cells of the abstention x format control, per model and dataset (interaction plot).

x: without / with the short-answer rule. Solid line, filled markers: prompt without the "uncertain" option (B0n -> B1).
Dashed line, open markers: prompt with the option (B0 -> B1u). Parallel lines = no interaction.
Reads: results/abstention/prereg_2x2_cells.csv
Writes: figures/out/F03_2x2_cells.{pdf,png}
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import common as C
import style as S

S.setup()
cel = {(r['model'], r['dataset'], r['cell']): float(r['acc'])
       for r in C.rows(S.TABLES / 'abstention' / 'prereg_2x2_cells.csv')}
SHORT = {'gemma3-4b': 'Gemma 3\n4B', 'medgemma4b': 'MedGemma 1.5\n4B', 'qwen25vl7b': 'Qwen2.5-VL\n7B',
         'huatuo7b': 'HuatuoGPT-V\n7B', 'lingshu7b': 'Lingshu\n7B$^{\\dagger}$', 'gemma3-27b': 'Gemma 3\n27B',
         'medgemma27b': 'MedGemma\n27B'}

fig, axes = plt.subplots(3, 7, figsize=(S.FULL_W, 3.9), sharex=True, sharey='row',
                         gridspec_kw={'wspace': 0.12, 'hspace': 0.16})
for i, (ds, ds_name) in enumerate(S.DATASETS.items()):
    for j, m in enumerate(S.MODEL_ORDER):
        ax = axes[i, j]
        colour = S.MODELS[m][3]
        ax.plot([0, 1], [cel[m, ds, 'B0'], cel[m, ds, 'B1u']], color=colour, lw=1.0, ls=(0, (3, 1.6)), marker='o',
                ms=3.8, mfc='white', mec=colour, mew=0.9, zorder=2)
        ax.plot([0, 1], [cel[m, ds, 'B0n'], cel[m, ds, 'B1']], color=colour, lw=1.1, marker='o', ms=3.8, mfc=colour,
                mec=colour, zorder=3)
        ax.set_xlim(-0.35, 1.35)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['no rule', 'rule'], fontsize=6.6)
        ax.grid(axis='y', zorder=0)
        ax.tick_params(axis='x', length=0)
        if i == 0:
            ax.set_title(SHORT[m], fontsize=6.6, linespacing=1.05)
        if j == 0:
            ax.set_ylabel(ds_name + '\nlenient acc. (\\%)', fontsize=7.4)
handles = [Line2D([], [], color=S.INK, lw=1.1, marker='o', ms=3.8, mfc=S.INK, mec=S.INK,
                  label=r'prompt without the ``uncertain" option (B0n $\rightarrow$ B1)'),
           Line2D([], [], color=S.INK, lw=1.0, ls=(0, (3, 1.6)), marker='o', ms=3.8, mfc='white', mec=S.INK,
                  label=r'prompt with the option (B0 $\rightarrow$ B1u)')]
fig.legend(handles=handles, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.045), columnspacing=1.6)
S.save(fig, 'F03_2x2_cells')
