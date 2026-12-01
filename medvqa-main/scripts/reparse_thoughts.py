"""Sensitivity analysis (PREREG_27B): re-parse S2 answers whose thought segment never closed.

Takes the last "Answer: ..." line of the stored generated_text, cleaned with the same short-answer parser.
Writes derived copies to analysis/reparse_source/runs/<run_id>/ (freeze.json copied; original runs untouched),
so judge.py can score them with --source analysis/reparse_source. B3s cannot be re-parsed: when the guide stage
ended inside a thought, the answer stage never ran.

  python scripts/reparse_thoughts.py RUN_ID [RUN_ID ...]
"""
import re
import shutil
import sys

import strategies as st
from common import ROOT, read_jsonl, write_jsonl

DST = ROOT/'analysis'/'reparse_source'


def reparse(text):
    lines = [l for l in (text or '').splitlines() if re.match(r'\s*\**\s*(final\s+)?answer\s*\**\s*:', l, re.I)]
    if not lines:
        return None
    ans = re.sub(r'^\s*\**\s*(final\s+)?answer\s*\**\s*:\s*', '', lines[-1], flags=re.I).strip().strip('*').strip()
    return ans or None


def main(run_ids):
    (DST/'runs').mkdir(parents=True, exist_ok=True)
    if not (DST/'data').exists():
        (DST/'data').symlink_to(ROOT/'data')
    for rid in run_ids:
        out, fixed, tried = [], 0, 0
        for p in read_jsonl(ROOT/'runs'/rid/'predictions.jsonl'):
            if p['strategy'] == 'S2' and p['status'] == 'incomplete':
                tried += 1
                a = reparse(p['stages'][-1].get('generated_text'))
                if a:
                    p = dict(p, answer=a, status='completed', reparsed=True)
                    fixed += 1
            out.append(p)
        d = DST/'runs'/rid
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT/'runs'/rid/'freeze.json', d/'freeze.json')
        write_jsonl(d/'predictions.jsonl', out)
        print(rid, 'incomplete S2', tried, 're-parsed', fixed)


if __name__ == '__main__':
    main(sys.argv[1:])
