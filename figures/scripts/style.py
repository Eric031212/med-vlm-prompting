"""Shared style for every paper figure. Import this first in each figure script.

Fonts: Computer Modern via LaTeX, to match the jmlr class used by both the CHIL and MIDL templates.
Widths: both templates have a 6.5 in text block; CHIL is two-column (about 3.15 in per column).
Colours: one hue per model family (Okabe-Ito, colour-blind safe); general = light, medical = dark.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / 'results'
OUT = ROOT / 'figures' / 'out'

FULL_W = 6.5    # in, text width (MIDL single column; CHIL figure*)
COL_W = 3.15    # in, one CHIL column

# model key -> (display name, tier, role, colour, marker)
MODELS = {
    'gemma3-4b':   ('Gemma 3 4B', '4B', 'general', '#7FB8DE', 'o'),
    'medgemma4b':  ('MedGemma 1.5 4B', '4B', 'medical', '#0072B2', 'o'),
    'qwen25vl7b':  ('Qwen2.5-VL 7B', '7B', 'general', '#F2B36B', 's'),
    'huatuo7b':    ('HuatuoGPT-Vision 7B', '7B', 'medical', '#D55E00', 's'),
    'lingshu7b':   ('Lingshu 7B$^{\\dagger}$', '7B', 'tuned', '#7A3B00', 'D'),
    'gemma3-27b':  ('Gemma 3 27B', '27B', 'general', '#7FB8DE', '^'),
    'medgemma27b': ('MedGemma 27B', '27B', 'medical', '#0072B2', '^'),
}
MODEL_ORDER = list(MODELS)
DATASETS = {'vqarad': 'VQA-RAD', 'slake': 'SLAKE', 'pathvqa': 'PathVQA'}

INK = '#222222'
GREY = '#8A8A8A'
LIGHT = '#D9D9D9'
POS = '#1B7837'   # gain
NEG = '#B2182B'   # loss


def setup():
    mpl.rcParams.update({
        'text.usetex': True,
        'text.latex.preamble': r'\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}',
        'font.family': 'serif',
        'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
        'axes.linewidth': 0.6, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
        'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'axes.spines.top': False, 'axes.spines.right': False,
        'grid.color': LIGHT, 'grid.linewidth': 0.5,
        'legend.frameon': False, 'lines.linewidth': 1.0,
        'pdf.fonttype': 42, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    })


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(OUT / f'{name}.png', dpi=300)
    plt.close(fig)
    print('wrote', OUT / f'{name}.pdf')
