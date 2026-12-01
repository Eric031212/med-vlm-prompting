"""F11. Lenient accuracy of every model x dataset x strategy as an annotated matrix.

Reads: results/main_table_all_tiers.csv.
Writes: figures/out/F11_accuracy_matrix.{pdf,png}
"""
import matplotlib.pyplot as plt
import numpy as np

import common as C
import style as S

S.setup()
acc = {(r['model'], r['dataset'], r['strategy']): float(r['lenient']) for r in C.rows(S.TABLES / 'main_table_all_tiers.csv')}
STRATS = [('S0', 'B0'), ('S1', 'B1'), ('S2', 'B2'), ('B3s', 'B3s'), ('C0', 'C0')]

fig, axes = plt.subplots(1, 3, figsize=(S.FULL_W, 2.5), sharey=True, gridspec_kw={'wspace': 0.05})
for ax, (ds, ds_name) in zip(axes, S.DATASETS.items()):
    M = np.array([[acc.get((m, ds, s), np.nan) for s, _ in STRATS] for m in S.MODEL_ORDER])
    im = ax.imshow(M, cmap='Blues', vmin=0, vmax=85, aspect='auto')
    for i, m in enumerate(S.MODEL_ORDER):
        best = np.nanmax(M[i])
        for j in range(len(STRATS)):
            v = M[i, j]
            if np.isnan(v):
                continue
            txt = rf'$\mathbf{{{v:.1f}}}$' if v == best else rf'${v:.1f}$'
            ax.text(j, i, txt, ha='center', va='center', fontsize=6.8, color='white' if v > 52 else S.INK)
    ax.set_title(ds_name)
    ax.set_xticks(range(len(STRATS)))
    ax.set_xticklabels([p for _, p in STRATS])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for yline in (1.5, 4.5):
        ax.axhline(yline, color='white', lw=2.5)
    ax.axvline(3.5, color='white', lw=2.5)
axes[0].set_yticks(range(len(S.MODEL_ORDER)))
axes[0].set_yticklabels([S.MODELS[m][0] for m in S.MODEL_ORDER])
cb = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.015)
cb.set_label(r'Lenient accuracy (\%)')
cb.outline.set_visible(False)
S.save(fig, 'F11_accuracy_matrix')
