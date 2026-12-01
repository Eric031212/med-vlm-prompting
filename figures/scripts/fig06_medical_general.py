"""F6. Medical minus general on the same questions, under the four prompts of the abstention x format control.

Reads: results/v3_4b7b/primary_comparisons_final.csv (across, S0 and S1; 68-contrast Holm family),
       results/v3_27b/contrasts.csv (H3; pre-registered 28-contrast family),
       results/abstention/prereg_2x2_contrasts.csv (across, B0n and B1u; 129-contrast family).
Filled marker = significant after Holm correction in its own family.
Writes: figures/out/F06_medical_general.{pdf,png}
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import common as C
import style as S

S.setup()
con = {}
for r in C.rows(S.TABLES / 'v3_4b7b' / 'primary_comparisons_final.csv'):
    if r['kind'] == 'across':
        con[r['model'], r['dataset'], r['contrast']] = r
for r in C.rows(S.TABLES / 'v3_27b' / 'contrasts.csv'):
    if r['hypothesis'] == 'H3':
        con[r['model'], r['dataset'], r['contrast']] = r
for r in C.rows(S.TABLES / 'abstention' / 'prereg_2x2_contrasts.csv'):
    if r['kind'] == 'across':
        con[r['model'], r['dataset'], r['contrast']] = r

PAIRS = [('medgemma4b-gemma3-4b', 'MedGemma 1.5 4B\n$-$ Gemma 3 4B', 'medgemma4b'),
         ('huatuo7b-qwen25vl7b', 'HuatuoGPT-V 7B\n$-$ Qwen2.5-VL 7B', 'huatuo7b'),
         ('lingshu7b-qwen25vl7b', 'Lingshu 7B$^{\\dagger}$\n$-$ Qwen2.5-VL 7B', 'lingshu7b'),
         ('medgemma27b-gemma3-27b', 'MedGemma 27B\n$-$ Gemma 3 27B', 'medgemma27b')]
CELLS = [('S0', 'B0', 's'), ('B0n', 'B0n', 'o'), ('B1u', 'B1u', 'D'), ('S1', 'B1', '^')]
STEP = 0.2

fig, axes = plt.subplots(1, 3, figsize=(S.FULL_W, 2.5), sharey=True, sharex=True, gridspec_kw={'wspace': 0.07})
for ax, (ds, ds_name) in zip(axes, S.DATASETS.items()):
    ax.axvline(0, color=S.INK, lw=0.6, zorder=1)
    for i, (p, _, m) in enumerate(PAIRS):
        colour = S.MODELS[m][3]
        for k, (key, _, mk) in enumerate(CELLS):
            r = con[p, ds, key]
            d, lo, hi, sig = float(r['diff']), float(r['lo']), float(r['hi']), float(r['p_holm']) < .05
            yy = i + (k - 1.5) * STEP
            ax.plot([lo, hi], [yy, yy], color=colour, lw=1.0, zorder=2)
            ax.plot(d, yy, marker=mk, ms=4.0, mfc=colour if sig else 'white', mec=colour, mew=0.9, zorder=3)
        if i:
            ax.axhline(i - 0.5, color=S.LIGHT, lw=0.6, zorder=0)
    ax.set_title(ds_name)
    ax.set_xlim(-13, 48)
    ax.set_xticks([-10, 0, 10, 20, 30, 40])
    for g in [-10, 10, 20, 30, 40]:
        ax.axvline(g, color=S.LIGHT, lw=0.5, zorder=0)
    ax.tick_params(axis='y', length=0)
axes[1].set_xlabel(r'Medical $-$ general in lenient accuracy (points); right of 0 = medical model ahead')
axes[0].set_yticks(range(len(PAIRS)))
axes[0].set_yticklabels([lab for _, lab, _ in PAIRS], linespacing=1.1)
axes[0].set_ylim(len(PAIRS) - 0.45, -0.55)

NOTE = {'B0': 'B0: no rule, option', 'B0n': 'B0n: no rule, no option', 'B1u': 'B1u: rule, option',
        'B1': 'B1: rule, no option'}
handles = [Line2D([], [], marker=mk, ms=4.0, mfc=S.INK, mec=S.INK, ls='-', lw=1.0, color=S.INK, label=NOTE[lab])
           for _, lab, mk in CELLS]
fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.1), columnspacing=1.4,
           handletextpad=0.4)
S.save(fig, 'F06_medical_general')
