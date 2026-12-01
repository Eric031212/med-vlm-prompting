"""Build unified inputs, references and dev/test manifests for VQA-RAD, SLAKE and PathVQA.

Unified input schema (one JSON object per question, gold answers kept in a separate file):
  sample_id, dataset, split, image_id, image_path (relative to the project root), image_sha256,
  question, answer_type (dataset label: CLOSED/OPEN), question_type (dataset label), qtype_group,
  group_id (images sharing a group never cross the dev/test boundary).

The runner reads only `question` and the image; labels are for stratification and analysis.
Selection rules are fixed here before any model output exists.
"""
import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

from common import PROJECT, ROOT, now, read_json, read_jsonl, sha, write_json, write_jsonl

V1 = ROOT/'data'/'raw'/'vqarad'  # written by vqarad_download.py + vqarad_audit.py
SEED = 42
DEV_SIZE = 200
PATHVQA_TEST_SIZE = 1000

# Coarse question-type groups, fixed before any result (plan section 3.2).
VQARAD_GLOBAL = {'MODALITY', 'PLANE', 'ORGAN'}
VQARAD_KNOWLEDGE = {'OTHER'}
SLAKE_GLOBAL = {'Modality', 'Plane', 'Organ'}


def vqarad_group(question_type):
    labels = {t.strip() for t in question_type.split(',')}
    if labels - VQARAD_GLOBAL - VQARAD_KNOWLEDGE:
        return 'local'
    return 'global' if labels & VQARAD_GLOBAL else 'knowledge'


def slake_group(content_type, base_type):
    if base_type == 'kg' or content_type == 'KG':
        return 'knowledge'
    return 'global' if content_type in SLAKE_GLOBAL else 'local'


def stratified_sample(rows, n, seed=SEED, keys=('answer_type', 'qtype_group')):
    """Proportional stratified sample (largest-remainder allocation), deterministic for a seed."""
    if n >= len(rows):
        return sorted(r['sample_id'] for r in rows)
    strata = collections.defaultdict(list)
    for r in sorted(rows, key=lambda r: r['sample_id']):
        strata[tuple(r[k] for k in keys)].append(r)
    quotas = {k: n * len(v) / len(rows) for k, v in strata.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    for k in sorted(quotas, key=lambda k: (alloc[k] - quotas[k], str(k)))[:n - sum(alloc.values())]:
        alloc[k] += 1
    rng = random.Random(seed)
    picked = []
    for k in sorted(strata, key=str):
        picked += [r['sample_id'] for r in rng.sample(strata[k], alloc[k])]
    return sorted(picked)


def manifest(name, ids, rows, rule):
    by_id = {r['sample_id']: r for r in rows}
    sel = [by_id[i] for i in ids]
    return {'name': name, 'seed': SEED, 'created_at': now(), 'sampling': rule, 'n': len(ids),
            'sample_ids': list(ids), 'n_images': len({r['image_id'] for r in sel}),
            'answer_type_counts': dict(collections.Counter(r['answer_type'] for r in sel)),
            'qtype_group_counts': dict(collections.Counter(r['qtype_group'] for r in sel))}


def check_disjoint(dev_rows, test_rows):
    shared_groups = {r['group_id'] for r in dev_rows} & {r['group_id'] for r in test_rows}
    shared_images = {r['image_sha256'] for r in dev_rows} & {r['image_sha256'] for r in test_rows}
    if shared_groups or shared_images:
        raise ValueError(f'Dev/test leakage: {len(shared_groups)} groups, {len(shared_images)} images')


def write_dataset(name, rows, refs, manifests, audit):
    out = ROOT/'data'/name
    write_jsonl(out/'inputs.jsonl', rows)
    write_jsonl(out/'references.jsonl', refs)
    for m in manifests:
        write_json(out/'manifests'/(m['name'] + '.json'), m)
    audit.update({'dataset': name, 'created_at': now(), 'inputs_sha256': sha(out/'inputs.jsonl'),
                  'references_sha256': sha(out/'references.jsonl'),
                  'manifests': {m['name']: {'n': m['n'], 'n_images': m['n_images'],
                                            'answer_type_counts': m['answer_type_counts'],
                                            'qtype_group_counts': m['qtype_group_counts']} for m in manifests}})
    write_json(out/'audit.json', audit)
    print(json.dumps(audit['manifests'], indent=1))


def prepare_vqarad():
    """Use the audited VQA-RAD files (vqarad_audit.py). The pilot's 5 dev and 100 inspected evaluation questions
    (pilot_manifests/, seed 42) are excluded from dev and from the primary test set."""
    src = read_jsonl(V1/'processed/inputs.jsonl')
    gold = {r['sample_id']: r['answer'] for r in read_jsonl(V1/'processed/references.jsonl')}
    v1_eval = set(read_json(V1/'pilot_manifests/evaluation.json')['sample_ids'])
    v1_dev = set(read_json(V1/'pilot_manifests/development.json')['sample_ids'])
    rows = [{'sample_id': r['sample_id'], 'dataset': 'vqarad', 'split': r['split'], 'image_id': r['image_id'],
             'image_path': r['image_path'], 'image_sha256': r['image_sha256'],
             'question': r['question'], 'answer_type': r['answer_type'], 'question_type': r['question_type'],
             'qtype_group': vqarad_group(r['question_type']), 'group_id': r['group_id']} for r in src]
    test = [r for r in rows if r['split'] == 'test']
    test_groups, test_images = {r['group_id'] for r in test}, {r['image_id'] for r in test}
    # The official release shares 202 images between train and test; keep only fully disjoint train rows.
    pool = [r for r in rows if r['split'] == 'train' and r['group_id'] not in test_groups
            and r['image_id'] not in test_images and r['sample_id'] not in v1_dev]
    dev_ids = stratified_sample(pool, DEV_SIZE)
    check_disjoint([r for r in rows if r['sample_id'] in set(dev_ids)], test)
    test_ids = sorted(r['sample_id'] for r in test)
    untouched = [i for i in test_ids if i not in v1_eval]
    manifests = [
        manifest('dev', dev_ids, rows, f'stratified by answer_type x qtype_group from {len(pool)} train questions '
                 'whose image and group never occur in the official test split; V1 development questions excluded'),
        manifest('test', test_ids, rows, 'official test split, all questions'),
        manifest('test_untouched', untouched, rows, 'official test minus the 100 V1 evaluation questions '
                 '(inspected in round 1); primary VQA-RAD test set'),
    ]
    refs = [{'sample_id': r['sample_id'], 'answer': gold[r['sample_id']]} for r in rows]
    write_dataset('vqarad', rows, refs, manifests, {'source': 'data/raw/vqarad/processed (OSF release, CC0)',
                  'v1_inputs_sha256': sha(V1/'processed/inputs.jsonl'), 'dev_pool_size': len(pool)})


def prepare_slake(raw):
    """SLAKE English questions. raw = folder with train.json, validation.json, test.json and imgs/."""
    raw = Path(raw)
    rows, refs = [], []
    for split in ['train', 'validation', 'test']:
        for q in json.loads((raw/f'{split}.json').read_text()):
            if q['q_lang'] != 'en':
                continue
            path = raw/'imgs'/q['img_name']
            sid = f"slake-{q['qid']}"
            rows.append({'sample_id': sid, 'dataset': 'slake', 'split': split, 'image_id': q['img_name'],
                         'image_path': str(path.resolve().relative_to(PROJECT)), 'image_sha256': sha(path),
                         'question': q['question'], 'answer_type': q['answer_type'].strip().upper(),
                         'question_type': q['content_type'],
                         'qtype_group': slake_group(q['content_type'], q.get('base_type')),
                         'group_id': q['img_name'].split('/')[0], 'location': q.get('location'),
                         'modality': q.get('modality')})
            refs.append({'sample_id': sid, 'answer': str(q['answer'])})
    if len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate SLAKE qids')
    test = [r for r in rows if r['split'] == 'test']
    test_groups, test_hashes = {r['group_id'] for r in test}, {r['image_sha256'] for r in test}
    pool = [r for r in rows if r['split'] == 'validation' and r['group_id'] not in test_groups
            and r['image_sha256'] not in test_hashes]
    dev_ids = stratified_sample(pool, DEV_SIZE)
    check_disjoint([r for r in rows if r['sample_id'] in set(dev_ids)], test)
    split_images = {s: {r['group_id'] for r in rows if r['split'] == s} for s in ['train', 'validation', 'test']}
    manifests = [manifest('dev', dev_ids, rows, f'stratified by answer_type x qtype_group from {len(pool)} English '
                          'validation questions whose image never occurs in test'),
                 manifest('test', sorted(r['sample_id'] for r in test), rows, 'official English test split')]
    write_dataset('slake', rows, refs, manifests, {
        'source': 'Hugging Face BoKelvin/SLAKE (card: CC-BY-4.0); original https://www.med-vqa.com/slake/',
        'raw_receipt': read_json(raw/'receipt.json') if (raw/'receipt.json').exists() else None,
        'dev_pool_size': len(pool), 'split_counts': dict(collections.Counter(r['split'] for r in rows)),
        'image_overlap': {'train_test': len(split_images['train'] & split_images['test']),
                          'validation_test': len(split_images['validation'] & split_images['test'])}})


def prepare_pathvqa(raw):
    """PathVQA from the parquet mirror. Images are extracted once, named by content hash."""
    import pyarrow.parquet as pq
    raw = Path(raw)
    img_dir = raw/'images'
    img_dir.mkdir(exist_ok=True)
    rows, refs = [], []
    for split in ['train', 'validation', 'test']:
        for f in sorted((raw/'data').glob(f'{split}-*.parquet')):
            for i, rec in enumerate(pq.read_table(f).to_pylist()):
                data = rec['image']['bytes']
                h = hashlib.sha256(data).hexdigest()
                path = img_dir/(h + '.jpg')
                if not path.exists():
                    path.write_bytes(data)
                answer = str(rec['answer']).strip()
                closed = answer.casefold() in ('yes', 'no')
                sid = f'pathvqa-{split}-{f.stem.split("-")[1]}-{i}'
                rows.append({'sample_id': sid, 'dataset': 'pathvqa', 'split': split, 'image_id': h,
                             'image_path': str(path.resolve().relative_to(PROJECT)), 'image_sha256': h,
                             'question': rec['question'], 'answer_type': 'CLOSED' if closed else 'OPEN',
                             'question_type': None, 'qtype_group': 'unlabeled', 'group_id': h})
                refs.append({'sample_id': sid, 'answer': answer})
    test = [r for r in rows if r['split'] == 'test']
    test_hashes = {r['image_sha256'] for r in test}
    pool = [r for r in rows if r['split'] == 'validation' and r['image_sha256'] not in test_hashes]
    dev_ids = stratified_sample(pool, DEV_SIZE)
    test_ids = stratified_sample(test, PATHVQA_TEST_SIZE)
    check_disjoint([r for r in rows if r['sample_id'] in set(dev_ids)], test)
    manifests = [manifest('dev', dev_ids, rows, f'stratified by answer type from {len(pool)} validation questions '
                          'whose image never occurs in test'),
                 manifest('test_sample', test_ids, rows, f'stratified {PATHVQA_TEST_SIZE}-question sample of the '
                          'official test split (answer type = yes/no answer)'),
                 manifest('test', sorted(r['sample_id'] for r in test), rows, 'official test split, all questions')]
    write_dataset('pathvqa', rows, refs, manifests, {
        'source': 'Hugging Face flaviagiammarino/path-vqa (card: MIT; image rights follow the original sources)',
        'raw_receipt': read_json(raw/'receipt.json') if (raw/'receipt.json').exists() else None,
        'dev_pool_size': len(pool), 'split_counts': dict(collections.Counter(r['split'] for r in rows))})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=['vqarad', 'slake', 'pathvqa'])
    ap.add_argument('--raw', help='Raw download folder (SLAKE, PathVQA)')
    args = ap.parse_args()
    if args.dataset == 'vqarad':
        prepare_vqarad()
    elif args.dataset == 'slake':
        prepare_slake(args.raw or ROOT/'data/raw/slake')
    else:
        prepare_pathvqa(args.raw or ROOT/'data/raw/pathvqa')


if __name__ == '__main__':
    main()
