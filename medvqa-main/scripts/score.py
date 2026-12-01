"""Strict scoring of runs, with paired image-clustered bootstrap CIs between strategies.

Strict = the pilot's normalization (case folding + whitespace) after stripping one trailing period.
Closed questions (dataset label) are also scored on the leading yes/no token.
Any non-completed record counts as incorrect. Lenient (judge) scores are added separately.
"""
import argparse
import collections
import random
import re

from common import ROOT, normalize, read_json, read_jsonl, write_json, write_jsonl

UNCERTAIN = {'uncertain', 'unknown', 'cannot determine', 'insufficient information', 'not enough information'}


def strict_norm(value):
    v = normalize(value)
    return v[:-1].rstrip() if v and v.endswith('.') else v


def yes_no(value):
    m = re.match(r'\W*(yes|no)\b', (value or '').casefold())
    return m.group(1) if m else None


def score_rows(predictions, inputs, references):
    rows = []
    for p in predictions:
        rec, gold = inputs[p['sample_id']], references[p['sample_id']]
        ok = p['status'] == 'completed' and strict_norm(p['answer']) not in UNCERTAIN
        rows.append({'sample_id': p['sample_id'], 'strategy': p['strategy'], 'image_id': rec['image_id'],
                     'answer_type': rec['answer_type'], 'qtype_group': rec['qtype_group'],
                     'question_type': rec['question_type'], 'status': p['status'],
                     'answer': p['answer'], 'reference': gold,
                     'strict': ok and strict_norm(p['answer']) == strict_norm(gold),
                     'closed_yes_no': (ok and yes_no(p['answer']) is not None and yes_no(p['answer']) == yes_no(gold))
                     if rec['answer_type'] == 'CLOSED' else None,
                     'inferred_type_agrees': p.get('inferred_answer_type') == rec['answer_type']})
    return rows


def summary(rows):
    def acc(subset, field='strict'):
        vals = [r[field] for r in subset if r[field] is not None]
        return {'n': len(vals), 'accuracy': sum(vals) / len(vals) if vals else None}
    out = {'overall': acc(rows), 'status_counts': dict(collections.Counter(r['status'] for r in rows)),
           'closed_yes_no': acc(rows, 'closed_yes_no'),
           'inferred_type_agreement': acc(rows, 'inferred_type_agrees')}
    for key in ['answer_type', 'qtype_group']:
        out['by_' + key] = {v: acc([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
    return out


def paired_bootstrap(rows, a, b, field='strict', n_boot=10000, seed=42):
    """Accuracy difference a - b over questions both strategies answered, resampling images."""
    by = collections.defaultdict(dict)
    for r in rows:
        by[r['sample_id']][r['strategy']] = r
    clusters = collections.defaultdict(list)
    for sid, d in by.items():
        if a in d and b in d and d[a][field] is not None:
            clusters[d[a]['image_id']].append(int(d[a][field]) - int(d[b][field]))
    if not clusters:
        return None
    keys = sorted(clusters)
    n = sum(len(v) for v in clusters.values())
    point = sum(sum(v) for v in clusters.values()) / n
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        pick = [clusters[rng.choice(keys)] for _ in keys]
        stats.append(sum(sum(v) for v in pick) / sum(len(v) for v in pick))
    stats.sort()
    return {'a': a, 'b': b, 'field': field, 'n_questions': n, 'n_images': len(keys), 'difference': point,
            'ci95': [stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--subset', help='Restrict to another manifest of the same dataset, e.g. test_untouched')
    ap.add_argument('--baseline', default='S0', help='Strategy that every other strategy is compared with')
    args = ap.parse_args()
    run = ROOT/'runs'/args.run_id
    freeze = read_json(run/'freeze.json')
    data = ROOT/'data'/freeze['dataset']
    inputs = {r['sample_id']: r for r in read_jsonl(data/'inputs.jsonl')}
    refs = {r['sample_id']: r['answer'] for r in read_jsonl(data/'references.jsonl')}
    preds = read_jsonl(run/'predictions.jsonl')
    if args.subset:
        keep = set(read_json(data/'manifests'/(args.subset + '.json'))['sample_ids'])
        preds = [p for p in preds if p['sample_id'] in keep]
    rows = score_rows(preds, inputs, refs)
    strategies = sorted({r['strategy'] for r in rows})
    metrics = {'run_id': args.run_id, 'subset': args.subset or freeze['manifest_name'],
               'strategies': {s: summary([r for r in rows if r['strategy'] == s]) for s in strategies},
               'paired_vs_' + args.baseline: [paired_bootstrap(rows, s, args.baseline)
                                              for s in strategies if s != args.baseline]}
    name = 'metrics' + ('_' + args.subset if args.subset else '')
    write_json(run/(name + '.json'), metrics)
    write_jsonl(run/(name + '_scored.jsonl'), rows)
    for s in strategies:
        m = metrics['strategies'][s]
        print(f"{s}: strict {m['overall']['accuracy']:.3f} (n={m['overall']['n']}), "
              f"closed yes/no {m['closed_yes_no']['accuracy']}, status {m['status_counts']}")
    for d in metrics['paired_vs_' + args.baseline]:
        if d:
            print(f"{d['a']} - {d['b']}: {d['difference']:+.3f} CI95 [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")


if __name__ == '__main__':
    main()
