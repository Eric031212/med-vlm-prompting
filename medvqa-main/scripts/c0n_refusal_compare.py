"""Exploratory: refusal wording under C0 and C0n on the same post-hoc measure (defined after seeing C0n outputs).

declined = frozen-rule abstain or hedge, or the post-hoc phrase regex (c0n_posthoc_checks.REFUSAL_RE).
Also the lenient accuracy on the remaining (answered) questions.  python3 scripts/c0n_refusal_compare.py
"""
import csv
from abstention_decomposition import RULE_PATH, classify
from c0n_posthoc_checks import DATASETS, MODELS, OUT, REFUSAL_RE
from common import ROOT, read_json, read_jsonl

rule, rows = read_json(RULE_PATH), []
inp = {d: {r['sample_id']: r['answer_type'] for r in read_jsonl(ROOT/'data'/d/'inputs.jsonl')} for d in DATASETS}
for m, tag in MODELS.items():
    for d in DATASETS:
        for strat, t in (('C0', tag), ('C0n', 'v3n')):
            rs = [r for r in read_jsonl(ROOT/'judge'/'runs'/f'{m}-{d}-test-{t}'/'scored.jsonl') if r['strategy'] == strat]
            dec = [bool(classify(r['answer'], rule) != 'answer' or REFUSAL_RE.search(r['answer'] or '')) for r in rs]
            cl = [x for x, r in zip(dec, rs) if inp[d][r['sample_id']] == 'CLOSED']
            ok = [bool(r['lenient']) for r, x in zip(rs, dec) if not x]
            rows.append({'model': m, 'dataset': d, 'cell': strat, 'n': len(rs), 'declined_posthoc_pct': round(100*sum(dec)/len(rs), 1),
                         'declined_posthoc_closed_pct': round(100*sum(cl)/len(cl), 1), 'n_answered': len(ok),
                         'acc_answered': round(100*sum(ok)/len(ok), 1) if ok else None})
with (OUT/'c0n_refusal_posthoc.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(*r.values())
