"""B4: offline majority votes (no new model calls).

Primary B4 (2026-10-25 design): the same model with different sampling seeds (`--self-seeds`). The voters are the
runs {model}-{dataset}-{split}-{tag}-s{k}; ties go to the greedy run's answer ({model}-{dataset}-{split}-{tag}),
then to the lowest seed. Supplementary: majority vote across same-size models (default mode, below).


Each model's answer for one strategy (default S1 = B1, format constraint) is reduced to a vote key:
the leading yes/no token if there is one, else the strict-normalized answer (score.strict_norm).
Failed, empty and "uncertain" answers abstain. The most frequent key wins; ties go to the key of
the highest-ranked model, where the ranking is the models' strict accuracy on the *dev* runs of the
same dataset and strategy (never test). Correctness of the voted answer is copied from a model that
gave that key, so "strict" and "lenient" (judge) use exactly the per-model scoring. Upper bound:
"oracle" = at least one model correct.

Limitation: keys are not merged semantically ("lung" and "lungs" are different votes).

  python scripts/vote.py --models gemma3-4b,medgemma4b --tier 4b
  python scripts/vote.py --models qwen25vl7b,huatuo7b,lingshu7b --tier 7b --metric lenient
"""
import argparse
import collections

from common import ROOT, now, read_json, read_jsonl, write_json
from judge import DEFAULT_SOURCE, JUDGE_DIR
from score import UNCERTAIN, paired_bootstrap, strict_norm, yes_no

DATASETS = ['vqarad', 'slake', 'pathvqa']
SUBSETS = {'vqarad': 'test_untouched'}  # primary VQA-RAD test subset (excludes the pilot's inspected questions)


def vote_key(answer, status):
    a = strict_norm(answer)
    if status != 'completed' or not a or a in UNCERTAIN:
        return None
    return yes_no(answer) or a


def load_run(source, run_id, strategy, metric):
    """{sample_id: {'key', 'correct', 'image_id'}} for one strategy of one run."""
    run = source/'runs'/run_id
    freeze = read_json(run/'freeze.json')
    data = source/'data'/freeze['dataset']
    inputs = {r['sample_id']: r for r in read_jsonl(data/'inputs.jsonl')}
    refs = {r['sample_id']: r['answer'] for r in read_jsonl(data/'references.jsonl')}
    lenient = {}
    if metric == 'lenient':
        path = JUDGE_DIR/'runs'/run_id/'scored.jsonl'
        if not path.exists():
            raise SystemExit(f'No judge scores for {run_id}; run judge.py summarize first.')
        lenient = {(r['sample_id'], r['strategy']): r['lenient'] for r in read_jsonl(path)}
    out = {}
    for p in read_jsonl(run/'predictions.jsonl'):
        if p['strategy'] != strategy:
            continue
        key = vote_key(p.get('answer'), p['status'])
        if metric == 'strict':
            gold = refs[p['sample_id']]
            correct = key is not None and strict_norm(p['answer']) == strict_norm(gold)
            if not correct and key is not None and strict_norm(gold) in ('yes', 'no'):
                correct = key == strict_norm(gold)  # same yes/no rule as the judge's rule-based route
        else:
            correct = lenient[(p['sample_id'], strategy)]
            if correct is None:  # unresolved judge output: counts as incorrect, as in v3_test_analysis.py
                print(f'Warning: unresolved judge output in {run_id}: {p["sample_id"]} {strategy}')
                correct = False
        out[p['sample_id']] = {'key': key, 'correct': bool(correct), 'image_id': inputs[p['sample_id']]['image_id']}
    return out


def majority(answers, ranking):
    """answers: {model: key or None}; ranking: models best first. Returns (key, model that supplied it)."""
    counts = collections.Counter(k for k in answers.values() if k is not None)
    if not counts:
        return None, None
    top = max(counts.values())
    tied = {k for k, c in counts.items() if c == top}
    for m in ranking:
        if answers.get(m) in tied:
            return answers[m], m
    raise AssertionError('unreachable')


def vote_dataset(per_model, ranking):
    """per_model: {model: {sample_id: rec}} over the same questions. Returns rows for score.paired_bootstrap."""
    ids = sorted(set.intersection(*(set(v) for v in per_model.values())))
    rows, stats = [], collections.Counter()
    for sid in ids:
        answers = {m: per_model[m][sid]['key'] for m in per_model}
        key, source_model = majority(answers, ranking)
        correct = source_model is not None and per_model[source_model][sid]['correct']
        image = per_model[ranking[0]][sid]['image_id']
        valid = [k for k in answers.values() if k is not None]
        stats['unanimous'] += len(valid) == len(answers) and len(set(valid)) == 1
        stats['unanimous_correct'] += len(valid) == len(answers) and len(set(valid)) == 1 and correct
        stats['all_abstain'] += key is None
        rows.append({'sample_id': sid, 'strategy': 'B4_vote', 'image_id': image, 'correct': correct})
        rows.append({'sample_id': sid, 'strategy': 'oracle', 'image_id': image,
                     'correct': any(per_model[m][sid]['correct'] for m in per_model)})
        for m in per_model:
            rows.append({'sample_id': sid, 'strategy': m, 'image_id': image, 'correct': per_model[m][sid]['correct']})
    return ids, rows, stats


def accuracy(rows, strategy):
    v = [r['correct'] for r in rows if r['strategy'] == strategy]
    return sum(v) / len(v) if v else None


def seed_vote(per_seed, greedy):
    """per_seed: {seed: {sample_id: rec}}; greedy: {sample_id: rec}. Rows for accuracy / paired_bootstrap."""
    ids = sorted(set(greedy).intersection(*(set(v) for v in per_seed.values())))
    seeds = sorted(per_seed)
    rows, stats = [], collections.Counter()
    for sid in ids:
        answers = {k: per_seed[k][sid]['key'] for k in seeds}
        counts = collections.Counter(a for a in answers.values() if a is not None)
        image = greedy[sid]['image_id']
        if counts:
            top = max(counts.values())
            tied = {a for a, c in counts.items() if c == top}
            stats['tie'] += len(tied) > 1
            if greedy[sid]['key'] in tied:
                correct = greedy[sid]['correct']
            else:
                k = next(k for k in seeds if answers[k] in tied)
                correct = per_seed[k][sid]['correct']
            stats['unanimous'] += len(counts) == 1 and sum(counts.values()) == len(seeds)
        else:
            correct = False
            stats['all_abstain'] += 1
        rows.append({'sample_id': sid, 'strategy': 'B4_seed_vote', 'image_id': image, 'correct': correct})
        rows.append({'sample_id': sid, 'strategy': 'greedy', 'image_id': image, 'correct': greedy[sid]['correct']})
        rows.append({'sample_id': sid, 'strategy': 'oracle', 'image_id': image,
                     'correct': any(per_seed[k][sid]['correct'] for k in seeds)})
        for k in seeds:
            rows.append({'sample_id': sid, 'strategy': f's{k}', 'image_id': image, 'correct': per_seed[k][sid]['correct']})
    return ids, rows, stats


def main_self_seeds(args, source):
    seeds = [int(x) for x in args.self_seeds.split(',')]
    result = {'mode': 'self_seeds', 'model': args.models, 'seeds': seeds, 'strategy': args.strategy, 'tag': args.tag,
              'split': args.split, 'metric': args.metric, 'generated_at': now(), 'datasets': {}}
    for ds in DATASETS:
        base = f'{args.models}-{ds}-{args.split}-{args.tag}'
        greedy = load_run(source, base, args.strategy, args.metric)
        per_seed = {k: load_run(source, f'{base}-s{k}', args.strategy, args.metric) for k in seeds}
        ids, rows, stats = seed_vote(per_seed, greedy)
        seed_acc = [accuracy(rows, f's{k}') for k in seeds]
        mean = sum(seed_acc) / len(seed_acc)
        sd = (sum((a - mean) ** 2 for a in seed_acc) / (len(seed_acc) - 1)) ** 0.5 if len(seed_acc) > 1 else 0.0
        boot_rows = [dict(r, strict=r['correct']) for r in rows]
        d = result['datasets'][ds] = {
            'n': len(ids), 'accuracy': {s: accuracy(rows, s) for s in ['B4_seed_vote', 'greedy', 'oracle']},
            'seed_accuracy': dict(zip([f's{k}' for k in seeds], seed_acc)), 'seed_mean': mean, 'seed_sd': sd,
            'tie_rate': stats['tie'] / len(ids), 'unanimous_rate': stats['unanimous'] / len(ids),
            'all_abstain': stats['all_abstain'],
            'vote_minus_greedy': paired_bootstrap(boot_rows, 'B4_seed_vote', 'greedy')}
        diff = d['vote_minus_greedy']
        print(f"{ds} n={d['n']}: greedy {d['accuracy']['greedy']:.3f} seeds {mean:.3f}±{sd:.3f} vote "
              f"{d['accuracy']['B4_seed_vote']:.3f} oracle {d['accuracy']['oracle']:.3f} | vote - greedy "
              f"{diff['difference']:+.3f} [{diff['ci95'][0]:+.3f}, {diff['ci95'][1]:+.3f}]")
    out = ROOT/'analysis'/'b4_seedvote'/f'{args.models}_{args.strategy}_{args.tag}_{args.split}_{args.metric}.json'
    write_json(out, result)
    print('Wrote', out.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', required=True, help='Comma-separated run-ID prefixes (one prefix with --self-seeds)')
    ap.add_argument('--tier', help='Label for the output file of a cross-model vote, e.g. 4b or 7b')
    ap.add_argument('--self-seeds', help='Primary B4: vote over these seeds of one model, e.g. 1,2,3')
    ap.add_argument('--split', default='dev', choices=['dev', 'test'], help='For --self-seeds')
    ap.add_argument('--strategy', default='S1')
    ap.add_argument('--tag', default='native2', help='Run tag: {model}-{dataset}-{dev|test}-{tag}')
    ap.add_argument('--metric', choices=['strict', 'lenient'], default='strict')
    ap.add_argument('--source', default=str(DEFAULT_SOURCE))
    args = ap.parse_args()
    from pathlib import Path
    source = Path(args.source).resolve()
    if args.self_seeds:
        return main_self_seeds(args, source)
    if not args.tier:
        raise SystemExit('--tier is required for a cross-model vote')
    models = args.models.split(',')
    if len(models) < 2:
        raise SystemExit('A vote needs at least two models')
    result = {'models': models, 'strategy': args.strategy, 'tag': args.tag, 'metric': args.metric,
              'note': 'Tie-break ranking from dev only. A 2-model vote is the dev-best model, except that it falls back to '
                      'the other model when the dev-best one abstains.'
              if len(models) == 2 else 'Tie-break ranking from dev only.', 'generated_at': now(), 'datasets': {}}
    for ds in DATASETS:
        dev = {m: load_run(source, f'{m}-{ds}-dev-{args.tag}', args.strategy, args.metric) for m in models}
        dev_acc = {m: sum(r['correct'] for r in v.values()) / len(v) for m, v in dev.items()}
        ranking = sorted(models, key=lambda m: (-dev_acc[m], models.index(m)))
        test = {m: load_run(source, f'{m}-{ds}-test-{args.tag}', args.strategy, args.metric) for m in models}
        views = [(ds + '/test', None)]
        if ds in SUBSETS:
            keep = set(read_json(source/'data'/ds/'manifests'/(SUBSETS[ds] + '.json'))['sample_ids'])
            views.append((ds + '/' + SUBSETS[ds], keep))
        for name, keep in views:
            per_model = {m: {k: v for k, v in test[m].items() if keep is None or k in keep} for m in models}
            ids, rows, stats = vote_dataset(per_model, ranking)
            best = ranking[0]
            # paired_bootstrap reads a boolean field; 'correct' plays the role of 'strict' here.
            boot_rows = [dict(r, strict=r['correct']) for r in rows]
            result['datasets'][name] = {
                'n': len(ids), 'dev_accuracy': dev_acc, 'dev_ranking': ranking,
                'accuracy': {s: accuracy(rows, s) for s in models + ['B4_vote', 'oracle']},
                'unanimous_rate': stats['unanimous'] / len(ids),
                'accuracy_when_unanimous': stats['unanimous_correct'] / stats['unanimous'] if stats['unanimous'] else None,
                'all_abstain': stats['all_abstain'],
                'vote_minus_dev_best': paired_bootstrap(boot_rows, 'B4_vote', best),
                'vote_minus_each': {m: paired_bootstrap(boot_rows, 'B4_vote', m) for m in models if m != best}}
            d = result['datasets'][name]
            acc = ' '.join(f"{m} {d['accuracy'][m]:.3f}" for m in models)
            diff = d['vote_minus_dev_best']
            print(f"{name} n={d['n']}: {acc} | vote {d['accuracy']['B4_vote']:.3f} oracle {d['accuracy']['oracle']:.3f} "
                  f"| vote - {best} {diff['difference']:+.3f} [{diff['ci95'][0]:+.3f}, {diff['ci95'][1]:+.3f}]")
    out = ROOT/'analysis'/'b4_vote'/f'{args.tier}_{args.strategy}_{args.tag}_{args.metric}.json'
    write_json(out, result)
    print('Wrote', out.relative_to(ROOT))


if __name__ == '__main__':
    main()
