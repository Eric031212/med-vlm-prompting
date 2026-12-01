"""Generate the LaTeX tables of the paper from results/ (no number is typed by hand).

Writes: tables/tab_main.tex (lenient accuracy, 7 models x 3 datasets x 5 strategies),
        tables/tab_medgen.tex (medical - general at B0 and B1, with 95% CI; bold = significant after Holm).
Run from anywhere: python figures/scripts/make_tables.py  (writes figures/tables/*.tex)
"""
import csv
from pathlib import Path

DRAFT = Path(__file__).resolve().parents[1]  # figures/
T = DRAFT.parent / 'results'
MODELS = [('gemma3-4b', 'Gemma 3 4B'), ('medgemma4b', 'MedGemma 1.5 4B'), ('qwen25vl7b', 'Qwen2.5-VL 7B'),
          ('huatuo7b', 'HuatuoGPT-Vision 7B'), ('lingshu7b', r'Lingshu 7B$^{\dagger}$'),
          ('gemma3-27b', 'Gemma 3 27B'), ('medgemma27b', 'MedGemma 27B')]
DS = ['vqarad', 'slake', 'pathvqa']
STR = ['S0', 'S1', 'S2', 'B3s', 'C0']
rows = lambda p: list(csv.DictReader(open(p)))

acc = {(r['model'], r['dataset'], r['strategy']): float(r['lenient']) for r in rows(T / 'main_table_all_tiers.csv')}
c0n_acc = {(r['model'], r['dataset']): float(r['acc']) for r in rows(T / 'c0n' / 'c0n_cells.csv') if r['cell'] == 'C0n'}


def header(k, names):
    """Column spec and header rows for k columns per dataset."""
    g, c = ('6pt', '3.6pt') if k > 5 else ('7pt', '4pt')
    return [r'\begin{tabular}{@{}l' + (r'@{\hspace{%s}}' % g + (r'r@{\hspace{%s}}' % c) * (k - 1) + 'r') * 3 + r'@{}}', r'\toprule',
            r' & \multicolumn{%d}{c}{VQA-RAD ($n{=}351$)} & \multicolumn{%d}{c}{SLAKE ($n{=}1{,}061$)} & \multicolumn{%d}{c}{PathVQA ($n{=}1{,}000$)}\\' % (k, k, k),
            r'\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}\cmidrule(l){%d-%d}' % (k + 1, k + 2, 2 * k + 1, 2 * k + 2, 3 * k + 1),
            'Model' + names * 3 + r'\\', r'\midrule']


out = header(6, ' & B0 & B1 & B2 & B3s & C0 & C0n')
for i, (m, name) in enumerate(MODELS):
    if i in (2, 5):
        out.append(r'\addlinespace[3pt]')
    cells = []
    for d in DS:
        vals = [acc[m, d, s] for s in STR]
        best = max(vals[:4])
        cells += [(r'\textbf{%.1f}' if v == best and j < 4 else '%.1f') % v for j, v in enumerate(vals)]
        cells.append('%.1f' % c0n_acc[m, d])
    out.append(name.replace('HuatuoGPT-Vision', 'HuatuoGPT-V') + ' & ' + ' & '.join(cells) + r'\\')  # short name: six columns per dataset
out += [r'\bottomrule', r'\end{tabular}']
(DRAFT / 'tables' / 'tab_main.tex').write_text('\n'.join(out) + '\n')

# strict accuracy, same layout
strict = {(r['model'], r['dataset'], r['strategy']): float(r['strict']) for r in rows(T / 'main_table_all_tiers.csv')}
out_s = header(5, ' & B0 & B1 & B2 & B3s & C0')
for i, (m, name) in enumerate(MODELS):
    if i in (2, 5):
        out_s.append(r'\addlinespace[3pt]')
    cells = []
    for d in DS:
        vals = [strict[m, d, s] for s in STR]
        best = max(vals[:4])
        cells += [(r'\textbf{%.1f}' if v == best and j < 4 else '%.1f') % v for j, v in enumerate(vals)]
    out_s.append(name + ' & ' + ' & '.join(cells) + r'\\')
out_s += [r'\bottomrule', r'\end{tabular}']
(DRAFT / 'tables' / 'tab_strict.tex').write_text('\n'.join(out_s) + '\n')

# medical - general
con = {}
for r in rows(T / 'v3_4b7b' / 'primary_comparisons_final.csv'):
    if r['kind'] == 'across':
        con[r['model'], r['dataset'], r['contrast']] = r
for r in rows(T / 'v3_27b' / 'contrasts.csv'):
    if r['hypothesis'] == 'H3':
        con[r['model'], r['dataset'], r['contrast']] = r
PAIRS = [('medgemma4b-gemma3-4b', r'MedGemma 4B $-$ Gemma 3 4B'), ('huatuo7b-qwen25vl7b', r'HuatuoGPT-V 7B $-$ Qwen2.5-VL 7B'),
         ('lingshu7b-qwen25vl7b', r'Lingshu 7B$^{\dagger}$ $-$ Qwen2.5-VL 7B'), ('medgemma27b-gemma3-27b', r'MedGemma 27B $-$ Gemma 3 27B')]
two = rows(T / 'abstention' / 'prereg_2x2_contrasts.csv')
for r in two:
    if r['kind'] == 'across':
        con[r['model'], r['dataset'], r['contrast']] = r
out = [r'\begin{tabular}{@{}llrrr@{}}', r'\toprule', r'Medical $-$ general pair & & VQA-RAD & SLAKE & PathVQA\\', r'\midrule']
for i, (p, name) in enumerate(PAIRS):
    for s, lab in (('S0', 'B0'), ('B0n', 'B0n'), ('B1u', 'B1u'), ('S1', 'B1')):
        cells = []
        for d in DS:
            r = con[p, d, s]
            txt = r'$%+.1f$ {\scriptsize$[%+.1f,%+.1f]$}' % (float(r['diff']), float(r['lo']), float(r['hi']))
            cells.append(r'\textbf{%s}' % txt.replace('$%+.1f$' % float(r['diff']), r'$\mathbf{%+.1f}$' % float(r['diff']))
                         if float(r['p_holm']) < .05 else txt)
        out.append((name if s == 'S0' else '') + f' & {lab} & ' + ' & '.join(cells) + r'\\')
    if i < len(PAIRS) - 1:
        out.append(r'\addlinespace[2pt]')
out += [r'\bottomrule', r'\end{tabular}']
(DRAFT / 'tables' / 'tab_medgen.tex').write_text('\n'.join(out) + '\n')

# 2x2 abstention x format control: within-model contrasts (pre-registered, Holm over 129)
w = {(r['model'], r['dataset'], r['contrast']): r for r in two if r['kind'] == 'within'}
CON = ['F0', 'F1', 'A0', 'I']
out = [r'\begin{tabular}{@{}l' + (r'@{\hspace{7pt}}' + 'r@{\\hspace{4pt}}' * 3 + 'r') * 3 + r'@{}}', r'\toprule',
       r' & \multicolumn{4}{c}{VQA-RAD} & \multicolumn{4}{c}{SLAKE} & \multicolumn{4}{c}{PathVQA}\\',
       r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}',
       'Model' + ' & F0 & F1 & A0 & I' * 3 + r'\\', r'\midrule']
for i, (m, name) in enumerate(MODELS):
    if i in (2, 5):
        out.append(r'\addlinespace[3pt]')
    cells = []
    for d in DS:
        for c in CON:
            r = w[m, d, c]
            cells.append((r'$\mathbf{%+.1f}$' if float(r['p_holm']) < .05 else r'$%+.1f$') % float(r['diff']))
    out.append(name + ' & ' + ' & '.join(cells) + r'\\')
out += [r'\bottomrule', r'\end{tabular}']
(DRAFT / 'tables' / 'tab_2x2.tex').write_text('\n'.join(out) + '\n')

# 2x2 cells: lenient accuracy and abstention rate (descriptive)
cel = {(r['model'], r['dataset'], r['cell']): r for r in rows(T / 'abstention' / 'prereg_2x2_cells.csv')}
CELLS = ['B0', 'B0n', 'B1u', 'B1']
out = [r'\begin{tabular}{@{}l' + (r'@{\hspace{7pt}}' + 'r@{\\hspace{4pt}}' * 4 + 'r') * 3 + r'@{}}', r'\toprule',
       r' & \multicolumn{5}{c}{VQA-RAD} & \multicolumn{5}{c}{SLAKE} & \multicolumn{5}{c}{PathVQA}\\',
       r'\cmidrule(lr){2-6}\cmidrule(lr){7-11}\cmidrule(l){12-16}',
       'Model' + ' & B0 & B0n & B1u & B1 & abst.' * 3 + r'\\', r'\midrule']
for i, (m, name) in enumerate(MODELS):
    if i in (2, 5):
        out.append(r'\addlinespace[3pt]')
    cells = []
    for d in DS:
        cells += ['%.1f' % float(cel[m, d, c]['acc']) for c in CELLS]
        cells.append('%.0f/%.0f' % (float(cel[m, d, 'B0']['abstain_pct']), float(cel[m, d, 'B1u']['abstain_pct'])))
    out.append(name + ' & ' + ' & '.join(cells) + r'\\')
out += [r'\bottomrule', r'\end{tabular}']
(DRAFT / 'tables' / 'tab_2x2_cells.tex').write_text('\n'.join(out) + '\n')

# selective view of B0 (descriptive): coverage, accuracy on answered questions, and B0n accuracy
out = [r'\begin{tabular}{@{}l' + (r'@{\hspace{9pt}}' + 'r@{\\hspace{5pt}}' * 2 + 'r') * 3 + r'@{}}', r'\toprule',
       r' & \multicolumn{3}{c}{VQA-RAD} & \multicolumn{3}{c}{SLAKE} & \multicolumn{3}{c}{PathVQA}\\',
       r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}',
       'Model' + r' & cov. & ans. & B0n' * 3 + r'\\', r'\midrule']
for i, (m, name) in enumerate(MODELS):
    if i in (2, 5):
        out.append(r'\addlinespace[3pt]')
    cells = []
    for d in DS:
        cells += ['%.1f' % float(cel[m, d, 'B0']['coverage_pct']), '%.1f' % float(cel[m, d, 'B0']['acc_answered']),
                  '%.1f' % float(cel[m, d, 'B0n']['acc'])]
    out.append(name + ' & ' + ' & '.join(cells) + r'\\')
out += [r'\bottomrule', r'\end{tabular}']
(DRAFT / 'tables' / 'tab_selective.tex').write_text('\n'.join(out) + '\n')

# no-image control: lenient accuracy, refusal rate, and accuracy on the answered questions (descriptive)
c0 = {(r['model'], r['dataset']): r for r in rows(T / 'abstention' / 'c0_refusal_test.csv')}
out = [r'\begin{tabular}{@{}l' + (r'@{\hspace{9pt}}' + 'r@{\\hspace{5pt}}' * 2 + 'r') * 3 + r'@{}}', r'\toprule',
       r' & \multicolumn{3}{c}{VQA-RAD} & \multicolumn{3}{c}{SLAKE} & \multicolumn{3}{c}{PathVQA}\\',
       r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}',
       'Model' + r' & acc. & ref. & ans.\ ($n$)' * 3 + r'\\', r'\midrule']
for i, (m, name) in enumerate(MODELS):
    if i in (2, 5):
        out.append(r'\addlinespace[3pt]')
    cells = []
    for d in DS:
        r = c0[m, d]
        cells += ['%.1f' % float(r['acc']), '%.1f' % float(r['abstain_pct']), '%.1f (%s)' % (float(r['acc_answered']), r['n_answered'])]
    out.append(name + ' & ' + ' & '.join(cells) + r'\\')
out += [r'\bottomrule', r'\end{tabular}']
(DRAFT / 'tables' / 'tab_c0.tex').write_text('\n'.join(out) + '\n')

# C0n: no image, no option (54-contrast family)
cn = {(r['model'], r['dataset'], r['cell']): r for r in rows(T / 'c0n' / 'c0n_cells.csv')}
ct = {(r['model'], r['dataset'], r['contrast']): r for r in rows(T / 'c0n' / 'c0n_contrasts.csv') if r['kind'] == 'within'}
bl = {(r['dataset'], r['answer_type']): r for r in rows(T / 'c0n' / 'c0n_baselines.csv')}
out = [r'\begin{tabular}{@{}l' + (r'@{\hspace{7pt}}' + 'r@{\\hspace{4pt}}' * 3 + 'r') * 3 + r'@{}}', r'\toprule',
       r' & \multicolumn{4}{c}{VQA-RAD} & \multicolumn{4}{c}{SLAKE} & \multicolumn{4}{c}{PathVQA}\\',
       r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}',
       'Model' + ' & C0n & cl. & N & V' * 3 + r'\\', r'\midrule']
for i, (m, name) in enumerate(MODELS):
    if i in (2, 5):
        out.append(r'\addlinespace[3pt]')
    cells = []
    for d in DS:
        cells += ['%.1f' % float(cn[m, d, 'C0n']['acc']), '%.1f' % float(cn[m, d, 'C0n']['acc_closed'])]
        for k in ('N', 'V'):
            r = ct[m, d, k]
            v = '$%+.1f$' % float(r['diff'])
            cells.append(r'$\mathbf{%+.1f}$' % float(r['diff']) if r['sig'] == 'True' else v)
    out.append(name + ' & ' + ' & '.join(cells) + r'\\')
cells = []
for d in DS:
    c, o = bl[d, 'CLOSED'], bl[d, 'OPEN']
    n = int(c['n']) + int(o['n'])
    allq = (float(c['acc']) * int(c['n']) + float(o['acc']) * int(o['n'])) / n
    cells += ['%.1f' % allq, '%.1f' % float(c['acc']), '', '']
out += [r'\addlinespace[3pt]', 'Majority answer & ' + ' & '.join(cells) + r'\\', r'\bottomrule', r'\end{tabular}']
(DRAFT / 'tables' / 'tab_c0n.tex').write_text('\n'.join(out) + '\n')

# A1 = B1 - B1u (the fifth within-model contrast of the 129-contrast family; appendix)
out = [r'\begin{tabular}{@{}lrrr@{}}', r'\toprule', r'Model & VQA-RAD & SLAKE & PathVQA\\', r'\midrule']
for i, (m, name) in enumerate(MODELS):
    if i in (2, 5):
        out.append(r'\addlinespace[3pt]')
    cells = []
    for d in DS:
        r = w[m, d, 'A1']
        txt = r'$%+.1f$ {\scriptsize$[%+.1f,%+.1f]$}' % (float(r['diff']), float(r['lo']), float(r['hi']))
        cells.append(txt.replace('$%+.1f$' % float(r['diff']), r'$\mathbf{%+.1f}$' % float(r['diff']))
                     if float(r['p_holm']) < .05 else txt)
    out.append(name + ' & ' + ' & '.join(cells) + r'\\')
out += [r'\bottomrule', r'\end{tabular}']
(DRAFT / 'tables' / 'tab_a1.tex').write_text('\n'.join(out) + '\n')

# all 28 pre-registered 27B contrasts (H1-H4), so that no registered contrast is left unreported
p27 = {(r['hypothesis'], r['model'], r['contrast'], r['dataset']): r for r in rows(T / 'v3_27b' / 'contrasts.csv')}
assert len(p27) == 28
NAME27 = {'gemma3-27b': 'Gemma 3', 'medgemma27b': 'MedGemma', 'medgemma27b-gemma3-27b': 'MedG. $-$ Gemma 3'}
ROWS27 = [('H1', '(S1-S0)27B-(S1-S0)4B', r'B1 $-$ B0: 27B $-$ 4B', ['gemma3-27b', 'medgemma27b']),
          ('H2', 'S2-S1', r'B2 $-$ B1', ['gemma3-27b', 'medgemma27b']),
          ('H2', 'B3s-S1', r'B3s $-$ B1', ['gemma3-27b', 'medgemma27b']),
          ('H3', 'S0', r'at B0', ['medgemma27b-gemma3-27b']),
          ('H3', 'S1', r'at B1', ['medgemma27b-gemma3-27b']),
          ('H4', 'swap27B-swap4B', r'swap rate: 27B $-$ 4B', ['gemma3-27b', 'medgemma27b'])]
out = [r'\begin{tabular}{@{}lllrrr@{}}', r'\toprule', r' & Contrast & Model & VQA-RAD & SLAKE & PathVQA\\', r'\midrule']
n27, last = 0, None
for h, c, lab, ms in ROWS27:
    if last and h != last:
        out.append(r'\addlinespace[3pt]')
    for j, m in enumerate(ms):
        cells = []
        for d in DS:
            r = p27.get((h, m, c, d))
            if r is None:
                cells.append('--')
                continue
            n27 += 1
            txt = r'$%+.1f$ {\scriptsize$[%+.1f,%+.1f]$}' % (float(r['diff']), float(r['lo']), float(r['hi']))
            cells.append(txt.replace('$%+.1f$' % float(r['diff']), r'$\mathbf{%+.1f}$' % float(r['diff']))
                         if float(r['p_holm']) < .05 else txt)
        out.append((h if h != last else '') + ' & ' + (lab if j == 0 else '') + ' & ' + NAME27[m] + ' & ' + ' & '.join(cells) + r'\\')
        last = h
assert n27 == 28
out += [r'\bottomrule', r'\end{tabular}']
(DRAFT / 'tables' / 'tab_prereg27.tex').write_text('\n'.join(out) + '\n')

# B5: no image, with a "look_for" hint and the option (descriptive; appendix)
b5 = {(r['model'], r['dataset']): float(r['lenient']) for r in rows(T / 'main_table_all_tiers.csv') if r['strategy'] == 'B5'}
out = [r'\begin{tabular}{@{}lrrr@{}}', r'\toprule', r'Model & VQA-RAD & SLAKE & PathVQA\\', r'\midrule']
for i, (m, name) in enumerate(MODELS):
    if i in (2, 5):
        out.append(r'\addlinespace[3pt]')
    out.append(name + ' & ' + ' & '.join('%.1f' % b5[m, d] for d in DS) + r'\\')
out += [r'\bottomrule', r'\end{tabular}']
(DRAFT / 'tables' / 'tab_b5.tex').write_text('\n'.join(out) + '\n')
