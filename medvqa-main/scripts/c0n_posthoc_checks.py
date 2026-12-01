"""Post-hoc checks on the C0n test outputs (no dev run for this control: the dev checks applied to test, reported as is).

Per model x dataset: record count and sample IDs vs the C0 run, statuses, cap hits / truncation, loops, empty answers,
the frozen-rule abstention share, and (exploratory, defined after seeing C0n outputs) a broader refusal-phrase share.
Also checks the model revision against the C0 run and that the run is marked dev_gate_waived.

  python3 scripts/c0n_posthoc_checks.py
"""
import collections
import csv
import re

from abstention_decomposition import RULE_PATH, classify
from common import ROOT, read_json, read_jsonl

MODELS = {'gemma3-4b': 'v3c', 'medgemma4b': 'v3c', 'qwen25vl7b': 'v3c', 'huatuo7b': 'v3c', 'lingshu7b': 'v3c',
          'gemma3-27b': 'v3h', 'medgemma27b': 'v3h'}
DATASETS = ['vqarad', 'slake', 'pathvqa']
OUT = ROOT/'analysis'/'c0n'
# Exploratory (post hoc, 2026-11-28): refusal wordings that the frozen rule does not cover. Reported separately.
REFUSAL_RE = re.compile(r'\b(insufficient|not enough|no image|without (an |the )?image|cannot (be )?(answer|determin)|'
                        r'unable to|not possible to|unknown|not available|n/?a\b|need (an |the )?image|uncertain)', re.I)


def loops(text, n=8, k=3):
    w = text.split()
    c = collections.Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return bool(c) and max(c.values()) >= k


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rule = read_json(RULE_PATH)
    rows = []
    for m, tag in MODELS.items():
        for ds in DATASETS:
            run = ROOT/'runs'/f'{m}-{ds}-test-v3n'
            if not (run/'status.json').exists():
                continue
            fz, old = read_json(run/'freeze.json'), read_json(ROOT/'runs'/f'{m}-{ds}-test-{tag}'/'freeze.json')
            recs = [r for r in read_jsonl(run/'predictions.jsonl') if r['strategy'] == 'C0n']
            cap = fz['protocol']['config']['max_new_tokens']['C0']
            st = collections.Counter(r['status'] for r in recs)
            gen = [(r['stages'][0].get('generated_text') or '') for r in recs]
            outt = [r['stages'][0].get('usage', {}).get('output_tokens', 0) for r in recs]
            ans = [r.get('answer') or '' for r in recs]
            rows.append({
                'model': m, 'dataset': ds, 'n': len(recs),
                'ids_match_C0': sorted(r['sample_id'] for r in recs) == sorted(old['sample_ids']),
                'revision_match_C0': fz['protocol']['config']['revision'] == old['protocol']['config']['revision'],
                'dev_gate_waived': bool(fz['protocol'].get('dev_gate_waived')),
                'completed': st.get('completed', 0), 'other_status': sum(v for k, v in st.items() if k != 'completed'),
                'cap_hits': sum(t >= cap for t in outt), 'truncated': sum(bool(r['stages'][0].get('truncated')) for r in recs),
                'loops': sum(loops(g) for g in gen), 'empty': sum(not a.strip() for a in ans),
                'frozen_abstain_pct': round(100 * sum(classify(a, rule) == 'abstain' for a in ans) / len(recs), 1),
                'frozen_hedge_pct': round(100 * sum(classify(a, rule) == 'hedge' for a in ans) / len(recs), 1),
                'refusal_phrase_pct_posthoc': round(100 * sum(bool(REFUSAL_RE.search(a)) for a in ans) / len(recs), 1),
                'median_out_tokens': sorted(outt)[len(outt) // 2],
            })
    with (OUT/'c0n_posthoc_checks.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
