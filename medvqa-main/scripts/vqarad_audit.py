"""Audit original files and freeze image/case-grouped development and evaluation samples."""
import argparse
import collections
import itertools
import random
import re
import urllib.parse
from pathlib import Path
from PIL import Image
from common import ROOT, digest, freeze_json, read_json, sha, write_json, write_jsonl


def case_id(url):
    value = urllib.parse.parse_qs(urllib.parse.urlparse(url.strip()).query).get('id', [None])[0]
    return value.lower() if value else None


def dhash(image):
    pixels = list(image.convert('L').resize((9, 8)).getdata())
    return sum((pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
               for y in range(8) for x in range(8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    raw = ROOT / 'data/raw/vqarad'
    source = read_json(raw / 'VQA_RAD Dataset Public.json')
    images, corrupt = {}, []
    for p in sorted((raw / 'images').glob('*')):
        try:
            with Image.open(p) as im:
                im.load()
                images[p.name] = {'image_id': p.name, 'sha256': sha(p), 'bytes': p.stat().st_size,
                    'format': im.format, 'mode': im.mode, 'width': im.width, 'height': im.height,
                    'pixel_sha256': digest(im.convert('RGB').tobytes() + str(im.size).encode()),
                    'dhash': f'{dhash(im):016x}'}
        except Exception as e:
            corrupt.append({'file': p.name, 'error': type(e).__name__})
    missing = sorted({r['image_name'] for r in source} - images.keys())
    if missing or corrupt:
        write_json(raw / 'audit_failure.json', {'missing': missing, 'corrupt': corrupt})
        raise ValueError('Image audit failed; see data/raw/vqarad/audit_failure.json')
    parent = {name: name for name in images}
    def find(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        parent[find(max(a, b))] = find(min(a, b))
    near = []
    for a, b in itertools.combinations(images, 2):
        dist = bin(int(images[a]['dhash'], 16) ^ int(images[b]['dhash'], 16)).count('1')
        exact = images[a]['sha256'] == images[b]['sha256']
        pixels = images[a]['pixel_sha256'] == images[b]['pixel_sha256']
        if dist <= 4 or exact or pixels:
            near.append({'image_a': a, 'image_b': b, 'dhash_distance': dist,
                         'byte_identical': exact, 'pixel_identical': pixels})
            union(a, b)
    by_case = collections.defaultdict(set)
    for r in source:
        c = case_id(r['image_case_url'])
        if c:
            by_case[c].add(r['image_name'])
    for names in by_case.values():
        for a, b in itertools.combinations(sorted(names), 2):
            union(a, b)
    records, references = [], []
    for index, r in enumerate(source):
        sid = 'vqarad-' + str(r['qid'])
        split = 'test' if r['phrase_type'].startswith('test_') else 'train'
        records.append({'sample_id': sid, 'image_id': r['image_name'],
            'image_path': 'data/raw/vqarad/images/' + r['image_name'],
            'image_sha256': images[r['image_name']]['sha256'], 'question': r['question'],
            'question_type': r['question_type'].strip(), 'answer_type': r['answer_type'].strip(),
            'split': split, 'patient_context': None, 'context_source': None,
            'case_id': case_id(r['image_case_url']), 'group_id': find(r['image_name']),
            'phrase_type': r['phrase_type'], 'source_row': index})
        references.append({'sample_id': sid, 'answer': str(r['answer']), 'source_row': index})
    assert len({r['sample_id'] for r in records}) == len(records)
    test = [r for r in records if r['split'] == 'test']
    train = [r for r in records if r['split'] == 'train']
    test_groups = {r['group_id'] for r in test}
    dev_pool = [r for r in train if r['group_id'] not in test_groups]
    rng = random.Random(args.seed)
    # One item per development group prevents a tiny smoke set from repeating images.
    rng.shuffle(dev_pool)
    dev = []
    for r in dev_pool:
        if r['group_id'] not in {s['group_id'] for s in dev}:
            dev.append(r)
        if len(dev) == 5:
            break
    # Proportional answer-type allocation, not artificial 50/50 balancing.
    counts = collections.Counter(r['answer_type'] for r in test)
    n = min(100, len(test))
    allocation = {k: int(n * v / len(test)) for k, v in counts.items()}
    for k in sorted(counts, key=lambda k: (-(n * counts[k] / len(test) - allocation[k]), k))[:n-sum(allocation.values())]:
        allocation[k] += 1
    selected = []
    for k in sorted(allocation):
        selected.extend(rng.sample([r for r in test if r['answer_type'] == k], allocation[k]))
    selected.sort(key=lambda r: r['sample_id'])
    assert not ({r['group_id'] for r in dev} & {r['group_id'] for r in selected})
    processed = raw / 'processed'
    write_jsonl(processed / 'inputs.jsonl', records)
    write_jsonl(processed / 'references.jsonl', references)
    write_jsonl(processed / 'images.jsonl', list(images.values()))
    manifests = raw / 'pilot_manifests'
    for name, subset in [('development', dev), ('evaluation', selected)]:
        freeze_json(manifests / (name + '.json'), {'name': name, 'seed': args.seed,
            'source_sha256': sha(raw / 'VQA_RAD Dataset Public.json'),
            'sample_ids': [r['sample_id'] for r in subset],
            'group_ids': sorted({r['group_id'] for r in subset}),
            'answer_type_counts': dict(collections.Counter(r['answer_type'] for r in subset)),
            'sampling': 'Development: one QA per group outside all official test groups. Evaluation: proportional OPEN/CLOSED sampling from original test rows.'})
    def overlap(key):
        return sorted({r[key] for r in train if r[key]} & {r[key] for r in test if r[key]})
    summary = {'source_qa': len(source), 'downloaded_images': len(images),
        'referenced_images': len({r['image_id'] for r in records}),
        'unreferenced_images': sorted(images.keys() - {r['image_id'] for r in records}),
        'image_bytes': sum(i['bytes'] for i in images.values()),
        'formats': dict(collections.Counter(i['format'] for i in images.values())),
        'missing_images': missing, 'corrupt_images': corrupt,
        'fields': list(source[0]), 'phrase_counts': dict(collections.Counter(r['phrase_type'] for r in source)),
        'answer_type_counts': dict(collections.Counter(r['answer_type'] for r in records)),
        'train_qa': len(train), 'test_qa': len(test),
        'train_images': len({r['image_id'] for r in train}), 'test_images': len({r['image_id'] for r in test}),
        'cross_split_image_ids': overlap('image_id'), 'cross_split_case_ids': overlap('case_id'),
        'near_duplicate_candidates': near, 'independent_context_count': 0,
        'development_qa': len(dev), 'development_eligible_qa': len(dev_pool),
        'evaluation_qa': len(selected), 'evaluation_answer_types': allocation,
        'development_evaluation_group_overlap': 0,
        'question_type_counts': dict(collections.Counter(r['question_type'] for r in selected)),
        'case_url_count_raw': len({r['image_case_url'] for r in source}),
        'case_id_count_normalized': len(by_case),
        'data_sha256': sha(processed / 'inputs.jsonl')}
    write_json(raw / 'data_audit.json', summary)
    write_jsonl(raw / 'data_examples.jsonl', [dict(r, answer=references[r['source_row']]['answer']) for r in dev])
    print({k: v for k, v in summary.items() if k not in ['cross_split_image_ids','cross_split_case_ids','near_duplicate_candidates','fields']})
    print('Cross-split image overlap:', len(summary['cross_split_image_ids']))
    print('Near-duplicate candidate pairs:', len(near))

if __name__ == '__main__':
    main()
