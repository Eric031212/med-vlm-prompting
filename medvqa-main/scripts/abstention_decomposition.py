"""Descriptive: how much of the B1 - B0 gain comes from questions where B0 abstained.

B0 (prompts/S0.txt) offers 'If the evidence is insufficient, answer "uncertain".'; B1 (S1_closed/S1_open) does not.
This script measures, per model x dataset on test (lenient accuracy, existing judged runs only):
  - abstention rate of S0 and S1, and of hedged non-answers (secondary category);
  - B1 - B0 split into the part from questions where B0 abstained and the part where B0 answered;
  - coverage and accuracy on answered questions for S0 and S1;
  - of the questions B1 fixes (B0 wrong, B1 right), the share where B0 abstained / hedged / answered.

The abstention rule was defined on dev S0/S1/C0 outputs only (2026-11-16, all 7 models x 3 datasets) and is frozen in
analysis/abstention/abstention_rule.json, written by `freeze` before `test` is run. Dev survey: explicit abstentions are the
bare token 'uncertain' (any case, optional period; per-run counts in the rule file); full sentences such as 'Therefore, the answer is
uncertain' occur in C0 only. Hedges ('it is difficult to determine ...') are long answers that are graded normally and are
not counted as abstentions.

  python scripts/abstention_decomposition.py freeze   # writes the rule and the dev counts
  python scripts/abstention_decomposition.py test     # applies the frozen rule to test
"""
import csv
import json
import re
import sys

from common import ROOT, read_json, read_jsonl, write_json
from v3_test_analysis import DATASETS, load

OUT = ROOT/'analysis'/'abstention'
RULE_PATH = OUT/'abstention_rule.json'
TIERS = {'gemma3-4b': 'v3c', 'medgemma4b': 'v3c', 'qwen25vl7b': 'v3c', 'huatuo7b': 'v3c', 'lingshu7b': 'v3c',
         'gemma3-27b': 'v3h', 'medgemma27b': 'v3h'}
DEV_TAGS = {'gemma3-4b': 'v3c', 'medgemma4b': 'v3c', 'qwen25vl7b': 'v3b', 'huatuo7b': 'v3b', 'lingshu7b': 'v3b',
            'gemma3-27b': 'v3h', 'medgemma27b': 'v3h'}

RULE = {
    'version': 1,
    'defined_on': 'dev S0/S1/C0 outputs only, 2026-11-16',
    'normalise': 'strip whitespace, lowercase, strip trailing/leading . " \' characters',
    'abstain_exact': ['uncertain'],
    'abstain_regex': r'\b(the answer is|it is) uncertain\b',
    'hedge_regex': r"\b(difficult|impossible|not possible|unable|cannot|can ?not|can't)\b[^.]{0,40}?\b(determine|diagnose|distinguish|identify|assess|tell)\b",
    'note': 'abstain = exact token after normalising, or the regex; hedge = secondary descriptive category, only for non-abstentions',
}


def classify(answer, rule):
    a = (answer or '').strip()
    norm = a.lower().strip('."\' ')
    if norm in rule['abstain_exact'] or re.search(rule['abstain_regex'], a, re.I):
        return 'abstain'
    if re.search(rule['hedge_regex'], a, re.I):
        return 'hedge'
    return 'answer'


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    counts = []
    for m, tag in DEV_TAGS.items():
        for ds in DATASETS:
            rows = read_jsonl(ROOT/'runs'/f'{m}-{ds}-dev-{tag}'/'predictions.jsonl')
            for s in ['S0', 'S1']:
                cls = [classify(r.get('answer'), RULE) for r in rows if r['strategy'] == s]
                counts.append({'model': m, 'dataset': ds, 'strategy': s, 'n': len(cls),
                               'abstain': cls.count('abstain'), 'hedge': cls.count('hedge')})
    write_json(RULE_PATH, {**RULE, 'dev_counts': counts})
    for c in counts:
        print(*c.values())


def rate(k, n):
    return round(100 * k / n, 1) if n else None


def test():
    rule = read_json(RULE_PATH)
    rows_out, fixed_out = [], []
    for m, tag in TIERS.items():
        for ds in DATASETS:
            by = {}
            for r in load(m, ds, tag):
                if r['strategy'] in ('S0', 'S1'):
                    by.setdefault(r['strategy'], {})[r['sample_id']] = (classify(r['answer'], rule), bool(r['lenient']))
            s0, s1 = by['S0'], by['S1']
            assert set(s0) == set(s1)
            n = len(s0)
            ab0 = [k for k in s0 if s0[k][0] == 'abstain']
            an0 = [k for k in s0 if s0[k][0] != 'abstain']
            part_ab = sum(int(s1[k][1]) - int(s0[k][1]) for k in ab0)
            part_an = sum(int(s1[k][1]) - int(s0[k][1]) for k in an0)
            cov = {s: [k for k in d if d[k][0] != 'abstain'] for s, d in by.items()}
            row = {'model': m, 'dataset': ds, 'n': n,
                   'S0_acc': rate(sum(v[1] for v in s0.values()), n), 'S1_acc': rate(sum(v[1] for v in s1.values()), n),
                   'S0_abstain_pct': rate(len(ab0), n), 'S1_abstain_pct': rate(n - len(cov['S1']), n),
                   'S0_hedge_pct': rate(sum(v[0] == 'hedge' for v in s0.values()), n),
                   'S1_minus_S0': rate(part_ab + part_an, n),
                   'from_S0_abstained': rate(part_ab, n), 'from_S0_answered': rate(part_an, n),
                   'S0_coverage': rate(len(cov['S0']), n), 'S1_coverage': rate(len(cov['S1']), n),
                   'S0_acc_answered': rate(sum(s0[k][1] for k in cov['S0']), len(cov['S0'])),
                   'S1_acc_answered': rate(sum(s1[k][1] for k in cov['S1']), len(cov['S1'])),
                   'S1_acc_on_S0_abstained': rate(sum(s1[k][1] for k in ab0), len(ab0)),
                   'S1_acc_on_S0_answered': rate(sum(s1[k][1] for k in an0), len(an0))}
            rows_out.append(row)
            fixed = [k for k in s0 if not s0[k][1] and s1[k][1]]
            broken = [k for k in s0 if s0[k][1] and not s1[k][1]]
            fixed_out.append({'model': m, 'dataset': ds, 'fixed': len(fixed), 'broken': len(broken),
                              'fixed_B0_abstain_pct': rate(sum(s0[k][0] == 'abstain' for k in fixed), len(fixed)),
                              'fixed_B0_hedge_pct': rate(sum(s0[k][0] == 'hedge' for k in fixed), len(fixed)),
                              'fixed_B0_answer_pct': rate(sum(s0[k][0] == 'answer' for k in fixed), len(fixed))})
    for name, rows in [('decomposition_test.csv', rows_out), ('fixed_items_test.csv', fixed_out)]:
        with (OUT/name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(name)
        for r in rows:
            print(*r.values())


if __name__ == '__main__':
    {'freeze': freeze, 'test': test}[sys.argv[1]]()
