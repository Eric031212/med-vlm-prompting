"""Calibration, selective prediction and image-evidence strength from S1 yes/no log-probabilities.

Scope: closed questions that the runner routed to the yes/no format and whose reference is yes or no.
For each, the runner scored the direct answers "yes"/"Yes"/"no"/"No" with the image and, with the same
prompt, without it. From these:

- p_img, p_noimg: P(yes) renormalized over the yes/no candidates.
- evidence: log-odds(yes | image) - log-odds(yes | no image). By Bayes' rule this is the log Bayes
  factor the image contributes, i.e. how far the image moved the model's belief.
- corrected: the PMI / prior-corrected decision, sign(evidence), with the weight fixed at 1 in advance
  (no tuning on any split). It asks "which answer did the image make more likely?".
- confidence = max(p, 1 - p) of the chosen answer; ECE uses 10 equal-width confidence bins.
- AURC: area under the risk-coverage curve when answering the most confident questions first
  (tied confidences enter together).

These are analyses of a frozen run; nothing here changes predictions.
"""
import argparse
import collections
import math
import random

from common import ROOT, now, read_json, read_jsonl, write_json
from score import yes_no

N_BINS = 10


def log_odds(lp):
    """log P(yes)/P(no) from candidate log-probs, pooling case variants."""
    lse = lambda a, b: max(a, b) + math.log1p(math.exp(-abs(a - b)))
    return lse(lp['yes'], lp['Yes']) - lse(lp['no'], lp['No'])


def sigmoid(x):
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def items(run_id, subset=None):
    run = ROOT/'runs'/run_id
    freeze = read_json(run/'freeze.json')
    data = ROOT/'data'/freeze['dataset']
    inputs = {r['sample_id']: r for r in read_jsonl(data/'inputs.jsonl')}
    refs = {r['sample_id']: r['answer'] for r in read_jsonl(data/'references.jsonl')}
    keep = set(read_json(data/'manifests'/(subset + '.json'))['sample_ids']) if subset else None
    out = []
    for p in read_jsonl(run/'predictions.jsonl'):
        if p['strategy'] != 'S1' or (keep is not None and p['sample_id'] not in keep):
            continue
        lp = p['stages'][0].get('yes_no_logprobs')
        gold = yes_no(refs[p['sample_id']])
        if not lp or gold is None or yes_no(refs[p['sample_id']]) != refs[p['sample_id']].strip().casefold():
            continue
        li, ln = log_odds(lp['image']), log_odds(lp['no_image'])
        out.append({'sample_id': p['sample_id'], 'image_id': inputs[p['sample_id']]['image_id'], 'gold': gold,
                    'logit_img': li, 'logit_noimg': ln, 'evidence': li - ln,
                    'p_img': sigmoid(li), 'p_noimg': sigmoid(ln),
                    'generated': yes_no(p['answer']) if p['answer'] else None})
    return freeze, out


def decisions(rows, kind):
    """(prediction, confidence) per row for a decision rule."""
    res = []
    for r in rows:
        if kind == 'image':
            p = r['p_img']
        elif kind == 'no_image':
            p = r['p_noimg']
        else:  # prior-corrected: the image's Bayes factor applied to a uniform prior
            p = sigmoid(r['evidence'])
        res.append(('yes' if p >= 0.5 else 'no', max(p, 1 - p)))
    return res


def summarize(rows, kind):
    dec = decisions(rows, kind)
    correct = [int(pred == r['gold']) for (pred, _), r in zip(dec, rows)]
    conf = [c for _, c in dec]
    n = len(rows)
    bins = []
    for b in range(N_BINS):
        lo, hi = b / N_BINS, (b + 1) / N_BINS
        idx = [i for i, c in enumerate(conf) if (lo <= c < hi) or (b == N_BINS - 1 and c == 1.0)]
        if idx:
            bins.append({'lo': lo, 'hi': hi, 'n': len(idx), 'confidence': sum(conf[i] for i in idx) / len(idx),
                         'accuracy': sum(correct[i] for i in idx) / len(idx)})
    ece = sum(b['n'] / n * abs(b['accuracy'] - b['confidence']) for b in bins) if n else None
    # Questions with tied confidence enter together (Gemma's probabilities saturate at 1.0, so any
    # within-tie order would be arbitrary). AURC weights each step by the number of questions added.
    order = sorted(range(n), key=lambda i: -conf[i])
    errors, k, curve, aurc = 0, 0, [], 0.0
    while k < n:
        t = conf[order[k]]
        group = [i for i in order[k:] if conf[i] == t]
        k += len(group)
        errors += sum(1 - correct[i] for i in group)
        curve.append({'coverage': k / n, 'accuracy': 1 - errors / k, 'threshold': t})
        aurc += len(group) * errors / k
    aurc = aurc / n if n else None
    brier = sum(((c if pred == 'yes' else 1 - c) - (r['gold'] == 'yes')) ** 2 for (pred, c), r in zip(dec, rows)) / n
    return {'n': n, 'accuracy': sum(correct) / n if n else None, 'ece': ece, 'brier': brier, 'aurc': aurc,
            'reliability': bins, 'risk_coverage': curve,
            'yes_rate': sum(pred == 'yes' for pred, _ in dec) / n if n else None,
            'correct': correct}


def bootstrap_diff(rows, a, b, metric, n_boot=2000, seed=42):
    """Image-cluster bootstrap CI of metric(a) - metric(b) on the same questions."""
    clusters = collections.defaultdict(list)
    for r in rows:
        clusters[r['image_id']].append(r)
    groups = list(clusters.values())
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        sample = [r for _ in groups for r in rng.choice(groups)]
        stats.append(summarize(sample, a)[metric] - summarize(sample, b)[metric])
    stats.sort()
    return [stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]]


def analyze(run_id, subset=None, n_boot=2000):
    freeze, rows = items(run_id, subset)
    out = {'run_id': run_id, 'dataset': freeze['dataset'], 'model': freeze['protocol']['config']['model'],
           'subset': subset or freeze['manifest_name'], 'created_at': now(), 'n': len(rows)}
    for kind in ['image', 'no_image', 'corrected']:
        s = summarize(rows, kind)
        s.pop('correct')
        out[kind] = s
    ev = [r['evidence'] for r in rows]
    out['evidence'] = {
        'mean_abs': sum(abs(e) for e in ev) / len(ev),
        'median_abs': sorted(abs(e) for e in ev)[len(ev) // 2],
        'image_flips_decision': sum((r['logit_img'] >= 0) != (r['logit_noimg'] >= 0) for r in rows) / len(rows),
        'moves_toward_gold': sum((r['evidence'] > 0) == (r['gold'] == 'yes') for r in rows if r['evidence'] != 0) / len(rows),
        'values': [round(e, 3) for e in ev], 'gold': [r['gold'] for r in rows]}
    out['generated_agrees_with_logprob'] = (sum(r['generated'] == ('yes' if r['p_img'] >= 0.5 else 'no')
                                                for r in rows) / len(rows))
    if n_boot:
        out['corrected_minus_image'] = {m: bootstrap_diff(rows, 'corrected', 'image', m, n_boot)
                                        for m in ['accuracy', 'ece', 'aurc']}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--subset')
    ap.add_argument('--n-boot', type=int, default=2000)
    args = ap.parse_args()
    res = analyze(args.run_id, args.subset, args.n_boot)
    write_json(ROOT/'runs'/args.run_id/('calibration' + ('_' + args.subset if args.subset else '') + '.json'), res)
    print(f"{args.run_id}: n={res['n']} evidence |mean| {res['evidence']['mean_abs']:.2f}, "
          f"image flips decision {100 * res['evidence']['image_flips_decision']:.0f}%")
    for kind in ['image', 'no_image', 'corrected']:
        s = res[kind]
        print(f"  {kind:9s} acc {100 * s['accuracy']:.1f}  ECE {s['ece']:.3f}  Brier {s['brier']:.3f}  AURC {s['aurc']:.3f}"
              f"  yes-rate {100 * s['yes_rate']:.0f}%")
    if 'corrected_minus_image' in res:
        print('  corrected - image CI95:', {k: [round(x, 3) for x in v] for k, v in res['corrected_minus_image'].items()})


if __name__ == '__main__':
    main()
