"""Left/right flip test (S1 vs S1F, image mirrored) on position questions: swap rate and correct side.

Swap rate: among questions where both answers name exactly one side, the share whose side changes after mirroring.
Correct side: S1 accuracy (strict side match) on questions whose reference names exactly one side.
Computes the same metrics for the earlier `*-testpos-flip2` runs.

  python scripts/laterality.py RUN_DIR [RUN_DIR ...]
"""
import re
import sys
from pathlib import Path

from common import read_jsonl


def side(text):
    t = re.findall(r'\b(left|right)\b', str(text or '').casefold())
    return t[0] if t and len(set(t)) == 1 else None


def rows(run_dir):
    run_dir = Path(run_dir)
    data = run_dir.parents[1]/'data'
    preds = read_jsonl(run_dir/'predictions.jsonl')
    ds = preds[0]['sample_id'].split('-')[0]
    refs = {r['sample_id']: r['answer'] for r in read_jsonl(data/ds/'references.jsonl')}
    images = {r['sample_id']: r['image_id'] for r in read_jsonl(data/ds/'inputs.jsonl')}
    by = {}
    for p in preds:
        by.setdefault(p['sample_id'], {})[p['strategy']] = p['answer']
    out = []
    for sid, a in by.items():
        out.append({'sample_id': sid, 'image': images[sid], 'orig': side(a.get('S1')), 'flip': side(a.get('S1F')),
                    'ref': side(refs[sid])})
    return out


def summary(r):
    both = [x for x in r if x['orig'] and x['flip']]
    lr = [x for x in r if x['ref']]
    return {'n': len(r), 'both_name_side': len(both), 'swapped': sum(x['orig'] != x['flip'] for x in both),
            'swap_rate': sum(x['orig'] != x['flip'] for x in both) / len(both) if both else None,
            'lr_questions': len(lr), 'correct_side': sum(x['orig'] == x['ref'] for x in lr)}


if __name__ == '__main__':
    for d in sys.argv[1:]:
        s = summary(rows(d))
        print(Path(d).name, s, 'swap %.1f%%' % (100 * s['swap_rate']) if s['swap_rate'] is not None else '')
