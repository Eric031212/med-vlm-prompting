"""Derived manifests for analyses, selected by dataset question-type labels (never by answers).

position: SLAKE content_type 'Position'; VQA-RAD question_type containing 'POS'.
"""
from common import ROOT, now, read_json, read_jsonl, write_json

RULES = {'slake': lambda r: r['question_type'] == 'Position',
         'vqarad': lambda r: 'POS' in {t.strip() for t in r['question_type'].split(',')}}
BASES = {'slake': ['dev', 'test'], 'vqarad': ['dev', 'test_untouched']}


def main():
    for d, rule in RULES.items():
        rows = {r['sample_id']: r for r in read_jsonl(ROOT/'data'/d/'inputs.jsonl')}
        for base in BASES[d]:
            ids = [i for i in read_json(ROOT/'data'/d/'manifests'/(base + '.json'))['sample_ids'] if rule(rows[i])]
            name = base + '_position'
            write_json(ROOT/'data'/d/'manifests'/(name + '.json'), {
                'name': name, 'created_at': now(), 'n': len(ids), 'sample_ids': ids,
                'sampling': f'questions of manifest {base} whose question-type label marks position questions',
                'n_images': len({rows[i]['image_id'] for i in ids})})
            print(d, name, len(ids))


if __name__ == '__main__':
    main()
