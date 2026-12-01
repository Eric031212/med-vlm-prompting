"""Offline tests for the additions: judge routing, cache, budget, freeze gate, validation, B4 vote."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))

import judge  # noqa: E402
import judge_validation as jv  # noqa: E402
import vote  # noqa: E402
from common import digest, read_jsonl, write_json, write_jsonl  # noqa: E402

CFG = {'provider': 'gemini', 'base_url': 'https://generativelanguage.googleapis.com', 'model': 'm',
       'thinking_level': 'low', 'max_output_tokens': 100, 'timeout_seconds': 1, 'max_retries': 1,
       'min_interval_seconds': 0, 'workers': 2, 'budget_usd': 5.0, 'max_calls': 100,
       'pricing': {'input_per_million': 0.3, 'output_per_million': 2.5}}


class GuidanceRequestTest(unittest.TestCase):
    def test_target_and_placebo_differ_only_in_the_crop(self):
        import strategies as st
        prompts = st.load_prompts()
        crops = ROOT/'data'/'testds'/'crops'
        crops.mkdir(parents=True, exist_ok=True)
        try:
            (crops/'x_target.png').write_bytes(b'a')
            (crops/'x_placebo.png').write_bytes(b'b')
            rec = {'sample_id': 'x', 'dataset': 'testds', 'question': 'Is the liver normal?', 'image_path': 'i.png', 'image_sha256': 'h'}
            t, p = (st.build_request(rec, s, prompts, {'S1': 16}, harness='native') for s in ('G_target', 'G_placebo'))
            self.assertEqual(t['text'], p['text'])
            self.assertIn('enlarged crop', t['text'])
            self.assertNotEqual(t['extra_image_sha256'], p['extra_image_sha256'])
            self.assertEqual(t['max_new_tokens'], 16)
            self.assertIn('G_target', st.SHORT_STAGES)
        finally:
            shutil.rmtree(ROOT/'data'/'testds')


class MinimalDescriptionTest(unittest.TestCase):
    def test_b3m_request_and_parse(self):
        import strategies as st
        prompts = st.load_prompts()
        rec = {'sample_id': 'x', 'dataset': 'testds', 'question': 'Which organ is shown?', 'image_path': 'i.png', 'image_sha256': 'h'}
        req = st.build_request(rec, 'B3m', prompts, {'S2': 64}, harness='native')
        self.assertIn('Summary:', req['text'])
        self.assertEqual(req['max_new_tokens'], 64)
        self.assertNotIn('B3m', st.SHORT_STAGES)
        self.assertEqual(st.protocol_prompts(prompts, ['B3m']).keys(), {'B3m', 'answer_format_closed', 'answer_format_open'})
        self.assertEqual(st.parse_stage('B3m', 'Summary: axial CT of the abdomen\nAnswer: Liver', 'OPEN'), 'Liver')


class CropRectangleTest(unittest.TestCase):
    def test_padding_minimum_and_clipping(self):
        import make_crops
        self.assertEqual(make_crops.rectangle([[10, 10, 80, 80]], 100, 100), (0, 0, 100, 100))
        x0, y0, x1, y1 = make_crops.rectangle([[50, 50, 2, 2]], 160, 160)
        self.assertGreaterEqual(x1 - x0, 20)
        self.assertGreaterEqual(y1 - y0, 20)
        self.assertAlmostEqual(make_crops.iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)


class FakeResponse:
    def __init__(self, text):
        self.text = text


def fake_generate(client, request):
    payload = request['contents'][0]['parts'][0]['text']
    label = 'equivalent' if '"lungs"' in payload else 'not_equivalent'
    return FakeResponse('{"label": "%s", "reason": "fake"}' % label)


def fake_parse(response):
    return {'status': 'completed', 'raw_output': response.text, 'response_model': 'm',
            'usage': {'input_tokens': 100, 'output_tokens': 10}}


class TempJudgeDir(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.saved = judge.JUDGE_DIR, judge.FROZEN, jv.JUDGE_DIR, jv.OUT
        judge.JUDGE_DIR, judge.FROZEN = self.tmp/'judge', self.tmp/'judge/FROZEN.json'
        jv.JUDGE_DIR, jv.OUT = judge.JUDGE_DIR, judge.JUDGE_DIR/'validation'

    def tearDown(self):
        judge.JUDGE_DIR, judge.FROZEN, jv.JUDGE_DIR, jv.OUT = self.saved
        shutil.rmtree(self.tmp)


class JudgeRoutingTests(unittest.TestCase):
    def route(self, answer, gold, status='completed'):
        return judge.classify({'status': status, 'answer': answer}, 'Which organ?', gold)

    def test_routes(self):
        self.assertEqual(self.route('Liver.', 'liver')[0], 'strict')
        self.assertEqual(self.route('uncertain', 'liver')[0], 'failed')
        self.assertEqual(self.route(None, 'liver')[0], 'failed')
        self.assertEqual(self.route('Liver', 'liver', status='incomplete')[0], 'failed')
        self.assertEqual(self.route('Yes, there is', 'Yes')[0], 'yes_no_right')
        self.assertEqual(self.route('No', 'Yes')[0], 'yes_no_wrong')
        route, item = self.route('Lungs', 'Lung')
        self.assertEqual(route, 'judge')
        self.assertEqual(item, {'question': 'Which organ?', 'reference': 'lung', 'candidate': 'lungs'})

    def test_request_is_blind(self):
        req = judge.build_request({'question': 'q', 'reference': 'r', 'candidate': 'c'}, CFG)
        text = req['contents'][0]['parts'][0]['text']
        for leak in ['sample', 'strategy', 'model', 'dataset', 'S1']:
            self.assertNotIn(leak, text)

    def test_parse_judgement(self):
        self.assertEqual(judge.parse_judgement('{"label": "equivalent", "reason": "x"}'), ('equivalent', 'x'))
        self.assertEqual(judge.parse_judgement('nope'), (None, 'unparseable'))
        self.assertEqual(judge.parse_judgement('{"label": "same"}'), (None, 'invalid_label'))

    def test_config_cap(self):
        judge.load_config()  # the checked-in config respects the budget cap


class JudgeCacheTests(TempJudgeDir):
    def test_cache_and_ledger(self):
        ledger = judge.Ledger(judge.JUDGE_DIR/'ledger.jsonl', CFG)
        item = {'question': 'Which organ?', 'reference': 'lung', 'candidate': 'lungs'}
        r1 = judge.judge_item(item, CFG, None, ledger, fake_generate, fake_parse)
        self.assertEqual(r1['label'], 'equivalent')
        calls = ledger.calls
        r2 = judge.judge_item(item, CFG, None, ledger, lambda *a: 1 / 0, fake_parse)  # must hit the cache
        self.assertEqual(r2['label'], 'equivalent')
        self.assertEqual(ledger.calls, calls)
        reopened = judge.Ledger(judge.JUDGE_DIR/'ledger.jsonl', CFG)
        self.assertAlmostEqual(reopened.spent, (100 * 0.3 + 10 * 2.5) / 1e6)

    def test_budget_cap(self):
        cfg = dict(CFG, budget_usd=1e-9)
        ledger = judge.Ledger(judge.JUDGE_DIR/'ledger.jsonl', cfg)
        r = judge.judge_item({'question': 'q', 'reference': 'a', 'candidate': 'b'}, cfg, None, ledger,
                             fake_generate, fake_parse)
        self.assertEqual(r['status'], 'budget_exhausted')
        self.assertEqual(ledger.calls, 0)

    def test_freeze_gate_tracks_protocol(self):
        self.assertFalse(judge.frozen_ok(CFG))
        write_json(judge.FROZEN, {'protocol_sha256': digest(judge.protocol(CFG))})
        self.assertTrue(judge.frozen_ok(CFG))
        self.assertFalse(judge.frozen_ok(dict(CFG, model='other')))


def make_source(tmp, models, predictions):
    """Tiny experiment folder: one dataset (slake) with dev and test runs per model."""
    data = tmp/'src/data/slake'
    ids = sorted({sid for per in predictions.values() for sid, _ in per})
    write_jsonl(data/'inputs.jsonl', [{'sample_id': s, 'question': 'Q ' + s, 'image_id': 'img' + s[-1],
                                       'answer_type': 'OPEN'} for s in ids])
    write_jsonl(data/'references.jsonl', [{'sample_id': s, 'answer': 'lung'} for s in ids])
    for m in models:
        for split in ['dev', 'test']:
            run = tmp/f'src/runs/{m}-slake-{split}-native2'
            write_json(run/'freeze.json', {'dataset': 'slake', 'manifest_name': split})
            write_jsonl(run/'predictions.jsonl', [{'sample_id': s, 'strategy': 'S1', 'status': 'completed',
                                                   'answer': a} for s, a in predictions[m]])
    return tmp/'src'


class JudgeSummaryTests(TempJudgeDir):
    def test_dedup_and_summary(self):
        preds = {'a': [('s1', 'lungs'), ('s2', 'liver')], 'b': [('s1', 'Lungs'), ('s2', 'lung')]}
        source = make_source(self.tmp, ['a', 'b'], preds)
        runs = judge.source_runs(source, '*-test-native2')
        items = judge.collect_items(runs, source)
        self.assertEqual(len(items), 2)  # 'lungs' and 'Lungs' are one triple
        ledger = judge.Ledger(judge.JUDGE_DIR/'ledger.jsonl', CFG)
        for i in items:
            judge.judge_item(i, CFG, None, ledger, fake_generate, fake_parse)
        by = judge.summarize_run(source/'runs/a-slake-test-native2', source, CFG)
        self.assertEqual(by['S1']['strict'], 0.0)
        self.assertEqual(by['S1']['lenient'], 0.5)
        by = judge.summarize_run(source/'runs/b-slake-test-native2', source, CFG)
        self.assertEqual((by['S1']['strict'], by['S1']['lenient']), (0.5, 1.0))

    def test_pending_items_block_lenient(self):
        source = make_source(self.tmp, ['a'], {'a': [('s1', 'lungs')]})
        by = judge.summarize_run(source/'runs/a-slake-test-native2', source, CFG)
        self.assertIsNone(by['S1']['lenient'])
        self.assertEqual(by['S1']['pending'], 1)


class ValidationTests(unittest.TestCase):
    def test_kappa(self):
        self.assertEqual(jv.cohen_kappa([(1, 1), (0, 0)], [0, 1]), 1.0)
        self.assertAlmostEqual(jv.cohen_kappa([(1, 1), (1, 0), (0, 1), (0, 0)], [0, 1]), 0.0)

    def test_sample_quota_and_strata(self):
        items = {}
        for n in range(60):
            label = jv.LABELS[n % 3]
            items[str(n)] = {'item_id': str(n), 'label': label, 'strata': {('m%d' % (n % 2), 'd')}}
        picked = jv.sample(items, quota={'equivalent': 6, 'partially_equivalent': 4, 'not_equivalent': 4})
        self.assertEqual(len(picked), 14)
        eq = [p for p in picked if p['label'] == 'equivalent']
        self.assertEqual(len(eq), 6)
        self.assertEqual({min(p['strata'])[0] for p in eq}, {'m0', 'm1'})  # round-robin over strata
        self.assertEqual(len({p['item_id'] for p in picked}), 14)


class VoteTests(unittest.TestCase):
    def test_vote_key(self):
        self.assertEqual(vote.vote_key('Yes, it is.', 'completed'), 'yes')
        self.assertEqual(vote.vote_key('Left Lung.', 'completed'), 'left lung')
        self.assertIsNone(vote.vote_key('Uncertain', 'completed'))
        self.assertIsNone(vote.vote_key('liver', 'incomplete'))

    def test_majority_and_tie_break(self):
        self.assertEqual(vote.majority({'a': 'x', 'b': 'y', 'c': 'y'}, ['a', 'b', 'c']), ('y', 'b'))
        self.assertEqual(vote.majority({'a': 'x', 'b': 'y', 'c': None}, ['b', 'a', 'c']), ('y', 'b'))
        self.assertEqual(vote.majority({'a': None, 'b': 'y'}, ['a', 'b']), ('y', 'b'))  # dev-best abstains
        self.assertEqual(vote.majority({'a': None, 'b': None}, ['a', 'b']), (None, None))

    def test_vote_dataset_end_to_end(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            preds = {'a': [('s1', 'lung'), ('s2', 'liver'), ('s3', 'heart')],
                     'b': [('s1', 'liver'), ('s2', 'lung'), ('s3', 'lung')],
                     'c': [('s1', 'lung'), ('s2', 'liver'), ('s3', 'uncertain')]}
            source = make_source(tmp, list(preds), preds)
            per_model = {m: vote.load_run(source, f'{m}-slake-test-native2', 'S1', 'strict') for m in preds}
            ids, rows, stats = vote.vote_dataset(per_model, ['a', 'b', 'c'])
            self.assertEqual(ids, ['s1', 's2', 's3'])
            self.assertAlmostEqual(vote.accuracy(rows, 'B4_vote'), 1 / 3)   # s1 right; s2 liver wrong; s3 tie -> a (heart)
            self.assertAlmostEqual(vote.accuracy(rows, 'oracle'), 1.0)
            self.assertEqual(stats['unanimous'], 0)
        finally:
            shutil.rmtree(tmp)


class NoImageNoOptionTest(unittest.TestCase):
    """C0n (2026-11-28): C0 without the "uncertain" sentence; no image, same cap, parser and truncation rule."""
    SENT = 'If the evidence is insufficient, answer "uncertain".'

    def test_prompt_and_request(self):
        p = st.load_prompts()
        self.assertEqual(p['C0'].replace(self.SENT + ' ', ''), p['C0n'])
        self.assertNotIn('uncertain', p['C0n'])
        rec = {'question': 'Is there a mass?', 'image_path': 'x.png', 'image_sha256': 'h', 'dataset': 'vqarad', 'sample_id': 's'}
        tokens = {'S0': 512, 'C0': 512}
        a = st.build_request(rec, 'C0n', p, tokens, harness='native')
        b = st.build_request(rec, 'C0', p, tokens, harness='native')
        self.assertIsNone(a['image_path'])
        self.assertEqual(a['max_new_tokens'], b['max_new_tokens'])
        self.assertNotIn('C0n', st.SHORT_STAGES)
        self.assertEqual(st.parse_stage('C0n', 'Yes', 'CLOSED'), st.parse_stage('C0', 'Yes', 'CLOSED'))
        self.assertEqual(st.parse_stage('C0n', 'uncertain', 'OPEN'), 'uncertain')

    def test_fake_run(self):
        tag = 'unittest-' + uuid.uuid4().hex[:8]
        try:
            res = subprocess.run([sys.executable, str(ROOT/'scripts/run_strategies.py'), '--config', 'configs/gemma3-4b.yaml',
                                  '--dataset', 'vqarad', '--manifest', 'dev', '--limit', '3', '--harness', 'native',
                                  '--strategies', 'C0n', '--run-id', tag, '--fake-model'], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            preds = read_jsonl(ROOT/'runs'/tag/'predictions.jsonl')
            self.assertEqual({p['strategy'] for p in preds}, {'C0n'})
            self.assertTrue(all(p['status'] == 'completed' for p in preds))
        finally:
            shutil.rmtree(ROOT/'runs'/tag, ignore_errors=True)

if __name__ == '__main__':
    unittest.main()


import json  # noqa: E402
import subprocess  # noqa: E402
import uuid  # noqa: E402

import strategies as st  # noqa: E402
from common import read_json  # noqa: E402

RECORD = {'sample_id': 'x1', 'question': 'Is the liver enlarged?', 'image_path': 'img.jpg', 'image_sha256': 'h'}
OPEN = dict(RECORD, question='Which organ is enlarged?')
FAKE_PROMPTS = dict(st.load_prompts(), P_B1_closed_3='Say yes or no only.', P_B1_open_3='One or two words.',
                    P_B2_3='Think step by step. Final line "Answer: <answer>". {answer_format}')
TOKENS = {'S0': 512, 'C0': 512, 'S1': 1024, 'S2': 1024, 'S3_observe': 512}


class V3StrategyTests(unittest.TestCase):
    def test_parse_b5(self):
        self.assertEqual(st.parse_b5('{"look_for": "liver", "answer": "Yes."}', 'CLOSED'), ('yes', 'liver'))
        self.assertEqual(st.parse_b5('```json\n{"look_for": "left lung", "answer": "Left lung."}\n```', 'OPEN'),
                         ('Left lung', 'left lung'))
        self.assertEqual(st.parse_b5('{"look_for": "x", "answer": "uncertain"}', 'CLOSED'), ('uncertain', 'x'))
        self.assertEqual(st.parse_b5('{"answer": "yes"}', 'CLOSED'), (None, None))  # look_for missing
        self.assertEqual(st.parse_b5('yes', 'CLOSED'), (None, None))
        self.assertEqual(st.parse_stage('B5', '{"look_for": "x", "answer": "No"}', 'CLOSED'), 'no')

    def test_v3_requests(self):
        b5 = st.build_request(RECORD, 'B5', FAKE_PROMPTS, TOKENS, harness='native')
        self.assertIsNone(b5['image_path'])
        self.assertIn('"yes" or "no"', b5['text'])
        self.assertEqual(b5['max_new_tokens'], 1024)
        d = st.build_request(RECORD, 'D', FAKE_PROMPTS, TOKENS, harness='native')
        self.assertIsNone(d['image_path'])
        self.assertTrue(d['text'].startswith('Is the liver enlarged?'))
        b3 = st.build_request(RECORD, 'B3', FAKE_PROMPTS, TOKENS, previous='Inspect the liver size.', harness='native')
        self.assertEqual(b3['image_path'], 'img.jpg')
        self.assertIn('Guide to the question', b3['text'])
        self.assertIn('Inspect the liver size.', b3['text'])
        with self.assertRaises(ValueError):
            st.build_request(RECORD, 'B3', FAKE_PROMPTS, TOKENS, harness='native')
        self.assertIn('Say yes or no only.', st.build_request(RECORD, 'P1.3', FAKE_PROMPTS, TOKENS, harness='native')['text'])
        self.assertIn('One or two words.', st.build_request(OPEN, 'P1.3', FAKE_PROMPTS, TOKENS, harness='native')['text'])
        p2 = st.build_request(OPEN, 'P2.3', FAKE_PROMPTS, TOKENS, harness='native')
        self.assertNotIn('{answer_format}', p2['text'])
        self.assertIn('shortest possible answer', p2['text'])
        self.assertEqual(p2['max_new_tokens'], 1024)
        self.assertIn('B3', st.SHORT_STAGES)
        self.assertIn('P1.3', st.SHORT_STAGES)
        self.assertNotIn('P2.3', st.SHORT_STAGES)
        self.assertEqual(st.parse_stage('P2.3', 'Reasoning.\nAnswer: Liver.', 'OPEN'), 'Liver')

    def test_protocol_prompts_only_include_used_prompts(self):
        self.assertEqual(sorted(st.protocol_prompts(FAKE_PROMPTS, ['S1', 'B5'])),
                         ['B5', 'S1_closed', 'S1_open', 'answer_format_closed', 'answer_format_open'])
        self.assertEqual(sorted(st.protocol_prompts(FAKE_PROMPTS, ['D'])), ['D_describe'])
        used = st.protocol_prompts(FAKE_PROMPTS, ['P1.3'])
        self.assertEqual(sorted(used), ['P_B1_closed_3', 'P_B1_open_3'])
        with self.assertRaises(ValueError):  # paraphrase file absent
            st.protocol_prompts({k: v for k, v in FAKE_PROMPTS.items() if not k.startswith('P_')}, ['P2.4'])
        # Every strategy resolves to existing prompt files (P from prompts/P/).
        st.protocol_prompts(st.load_prompts(), st.STRATEGIES)

    def test_promptgen_validation(self):
        import gen_prompts as gp
        good = ['Look at the image and reply with exactly one word: yes or no. Nothing else, please. %d' % k
                for k in range(10)]
        self.assertEqual(gp.validate('B1_closed', good), [])
        self.assertTrue(gp.validate('B1_closed', good[:9]))
        self.assertTrue(gp.validate('B1_closed', [good[0]] * 10))
        b2 = ['Reason step by step about the image first. Then end with a final line "Answer: <answer>". '
              'Only that final line follows this rule: {answer_format} %d' % k for k in range(10)]
        self.assertEqual(gp.validate('B2', b2), [])
        self.assertTrue(gp.validate('B2', [p.replace('{answer_format}', '') for p in b2]))


class V3PipelineTests(unittest.TestCase):
    def cli(self, *args):
        return subprocess.run([sys.executable, str(ROOT/'scripts/run_strategies.py'), '--config', 'configs/gemma3-4b.yaml',
                               '--dataset', 'vqarad', '--manifest', 'dev', '--limit', '4', '--harness', 'native',
                               '--fake-model', *args], cwd=ROOT, capture_output=True, text=True)

    def test_describer_b3_b5_and_seeds(self):
        tag = 'unittest-' + uuid.uuid4().hex[:8]
        ids = [tag + s for s in ['-d', '-b', '-s1', '-s2']]
        try:
            res = self.cli('--strategies', 'B3', '--run-id', ids[1], '--descriptions', ids[0])
            self.assertNotEqual(res.returncode, 0)  # describer run does not exist yet
            res = self.cli('--strategies', 'D', '--run-id', ids[0])
            self.assertEqual(res.returncode, 0, res.stderr)
            res = self.cli('--strategies', 'B5,B3,S1', '--run-id', ids[1], '--descriptions', ids[0])
            self.assertEqual(res.returncode, 0, res.stderr)
            preds = read_jsonl(ROOT/'runs'/ids[1]/'predictions.jsonl')
            self.assertTrue(all(p['status'] == 'completed' for p in preds))
            b5 = [p for p in preds if p['strategy'] == 'B5']
            self.assertTrue(all(p['stages'][0]['look_for'] == 'the liver' for p in b5))
            freeze = read_json(ROOT/'runs'/ids[1]/'freeze.json')
            self.assertEqual(freeze['descriptions_run'], ids[0])
            self.assertIn('describer_protocol_sha256', freeze['protocol'])
            keys = []
            for seed, run_id in [(1, ids[2]), (2, ids[3])]:
                res = self.cli('--strategies', 'S1', '--run-id', run_id, '--sample-seed', str(seed))
                self.assertEqual(res.returncode, 0, res.stderr)
                fr = read_json(ROOT/'runs'/run_id/'freeze.json')
                self.assertEqual(fr['sample_seed'], seed)
                self.assertEqual(fr['protocol']['sampling'], {'temperature': 0.7, 'top_p': 0.95})
                p = read_jsonl(ROOT/'runs'/run_id/'predictions.jsonl')[0]['stages'][0]
                self.assertIsNotNone(p['sampling'])
                keys.append(p['cache_key'])
            self.assertNotEqual(keys[0], keys[1])
            # Same protocol for different seeds, so one signed-off dev run gates every seed's test run.
            self.assertEqual(read_json(ROOT/'runs'/ids[2]/'freeze.json')['protocol'],
                             read_json(ROOT/'runs'/ids[3]/'freeze.json')['protocol'])
        finally:
            for r in ids:
                shutil.rmtree(ROOT/'runs'/r, ignore_errors=True)


import attention as at  # noqa: E402


class AttentionTests(unittest.TestCase):
    DETS = [{'Left Lung': [0, 0, 10, 20]}, {'Right Lung': [10, 0, 10, 20]}, {'Nodule': [12, 5, 2, 2]}, {'Heart': [5, 10, 8, 8]}]

    def test_targets(self):
        self.assertEqual(at.targets('Is the left lung healthy?', self.DETS), (['Left Lung'], 'full_label'))
        self.assertEqual(at.targets('Do the lungs look normal?', self.DETS), (['Left Lung', 'Right Lung'], 'organ_word'))
        self.assertEqual(at.targets('Where is the abnormality?', self.DETS), (['Nodule'], 'lesion_question'))
        self.assertEqual(at.targets('Which organ is the largest?', self.DETS, answer='Heart'), (['Heart'], 'answer_organ'))
        self.assertEqual(at.targets('What modality is used?', self.DETS), ([], 'none'))
        self.assertEqual(at.targets('Which organ is the largest?', self.DETS), ([], 'none'))  # no answer, no target

    def test_coverage_and_ratio(self):
        cov = at.cell_coverage([[0, 0, 10, 20]], 2, 2, 20, 20)  # left half of a 20x20 image
        self.assertEqual(cov, [[1.0, 0.0], [1.0, 0.0]])
        mass, area, ratio = at.inside_ratio([[0.4, 0.1], [0.4, 0.1]], cov)
        self.assertAlmostEqual(mass, 0.8)
        self.assertAlmostEqual(area, 0.5)
        self.assertAlmostEqual(ratio, 1.6)
        self.assertEqual(at.inside_ratio([[0, 0], [0, 0]], cov), (None, None, None))


class V3cTests(unittest.TestCase):
    def test_b3s_requests(self):
        g = st.build_request(RECORD, 'B3s_guide', FAKE_PROMPTS, TOKENS, harness='native')
        self.assertEqual(g['image_path'], 'img.jpg')
        self.assertIn('which part of the image', g['text'])
        self.assertEqual(g['max_new_tokens'], 512)
        a = st.build_request(RECORD, 'B3s_answer', FAKE_PROMPTS, TOKENS, previous='Look at the liver.', harness='native')
        self.assertIn('written earlier by you', a['text'])
        self.assertIn('Look at the liver.', a['text'])
        self.assertIn('B3s_answer', st.SHORT_STAGES)
        self.assertEqual(sorted(st.protocol_prompts(FAKE_PROMPTS, ['B3s'])),
                         ['B3s_answer', 'B3s_guide', 'answer_format_closed', 'answer_format_open'])

    def test_seed_vote(self):
        def rec(key, correct):
            return {'key': key, 'correct': correct, 'image_id': 'i'}
        greedy = {'a': rec('x', True), 'b': rec('y', False), 'c': rec('z', False)}
        per_seed = {1: {'a': rec('x', True), 'b': rec('q', True), 'c': rec(None, False)},
                    2: {'a': rec('w', False), 'b': rec('q', True), 'c': rec(None, False)},
                    3: {'a': rec('v', False), 'b': rec('y', False), 'c': rec(None, False)}}
        ids, rows, stats = vote.seed_vote(per_seed, greedy)
        got = {r['sample_id']: r['correct'] for r in rows if r['strategy'] == 'B4_seed_vote'}
        self.assertEqual(got, {'a': True, 'b': True, 'c': False})  # a: 3-way tie -> greedy key x; b: majority q
        self.assertEqual(stats['all_abstain'], 1)
        self.assertEqual(stats['tie'], 1)

    def test_b3s_fake_run_and_cache_only_rebuild(self):
        tag = 'unittest-' + uuid.uuid4().hex[:8]
        base = [sys.executable, str(ROOT/'scripts/run_strategies.py'), '--config', 'configs/gemma3-4b.yaml',
                '--dataset', 'vqarad', '--manifest', 'dev', '--limit', '3', '--harness', 'native', '--strategies', 'B3s,S1']
        try:
            res = subprocess.run(base + ['--run-id', tag, '--fake-model'], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            preds = read_jsonl(ROOT/'runs'/tag/'predictions.jsonl')
            b3s = [p for p in preds if p['strategy'] == 'B3s']
            self.assertTrue(all(p['status'] == 'completed' and len(p['stages']) == 2 for p in b3s))
            # Rebuild under another run ID from the copied cache only: identical answers, no model.
            shutil.copytree(ROOT/'runs'/tag/'cache', ROOT/'runs'/(tag + '-r')/'cache')
            res = subprocess.run(base + ['--run-id', tag + '-r', '--cache-only'], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            again = read_jsonl(ROOT/'runs'/(tag + '-r')/'predictions.jsonl')
            self.assertEqual([p['answer'] for p in again], [p['answer'] for p in preds])
            # A miss aborts without writing a failure record.
            res = subprocess.run(base[:-1] + ['B3s,S0', '--run-id', tag + '-m', '--cache-only'], cwd=ROOT,
                                 capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn('CacheMiss', res.stderr)
        finally:
            for r in [tag, tag + '-r', tag + '-m']:
                shutil.rmtree(ROOT/'runs'/r, ignore_errors=True)


class AbstentionControlTest(unittest.TestCase):
    """B0n / B1u (2026-11-16): exactly one sentence differs from S0 / S1."""
    SENT = 'If the evidence is insufficient, answer "uncertain".'

    def test_prompts_differ_by_one_sentence(self):
        p = st.load_prompts()
        self.assertEqual(p['S0'].replace(self.SENT + ' ', ''), p['B0n'])
        for t in ('closed', 'open'):
            self.assertEqual(p['B1u_' + t].replace(self.SENT + ' ', ''), p['S1_' + t])
        rec = {'question': 'Is there a mass?', 'image_path': 'x.png', 'image_sha256': 'h', 'dataset': 'vqarad', 'sample_id': 's'}
        tokens = {'S0': 512, 'S1': 1024}
        for new, old in (('B0n', 'S0'), ('B1u', 'S1')):
            a = st.build_request(rec, new, p, tokens, harness='native')
            b = st.build_request(rec, old, p, tokens, harness='native')
            self.assertEqual(a['max_new_tokens'], b['max_new_tokens'])
            self.assertEqual(a['image_path'], b['image_path'])
        self.assertIn('B1u', st.SHORT_STAGES)
        self.assertNotIn('B0n', st.SHORT_STAGES)

    def test_b1u_parser(self):
        self.assertEqual(st.parse_stage('B1u', 'Uncertain.', 'CLOSED'), 'uncertain')
        self.assertEqual(st.parse_stage('B1u', 'uncertain', 'OPEN'), 'uncertain')
        self.assertEqual(st.parse_stage('B1u', 'No', 'CLOSED'), 'no')
        self.assertEqual(st.parse_stage('B1u', 'Left lung.\nmore', 'OPEN'), st.parse_stage('S1', 'Left lung.\nmore', 'OPEN'))
        self.assertEqual(st.parse_stage('B0n', 'uncertain', 'OPEN'), 'uncertain')

    def test_fake_run(self):
        tag = 'unittest-' + uuid.uuid4().hex[:8]
        try:
            res = subprocess.run([sys.executable, str(ROOT/'scripts/run_strategies.py'), '--config', 'configs/gemma3-4b.yaml',
                                  '--dataset', 'vqarad', '--manifest', 'dev', '--limit', '3', '--harness', 'native',
                                  '--strategies', 'B0n,B1u', '--run-id', tag, '--fake-model'], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            preds = read_jsonl(ROOT/'runs'/tag/'predictions.jsonl')
            self.assertEqual(sorted({p['strategy'] for p in preds}), ['B0n', 'B1u'])
            self.assertTrue(all(p['status'] == 'completed' for p in preds))
        finally:
            shutil.rmtree(ROOT/'runs'/tag, ignore_errors=True)
