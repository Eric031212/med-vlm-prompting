import shutil
import subprocess
import sys
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))

import calibration  # noqa: E402
import prepare_data  # noqa: E402
import score  # noqa: E402
import strategies as st  # noqa: E402
from common import read_json, read_jsonl  # noqa: E402


class StrategyTests(unittest.TestCase):
    def test_infer_answer_type(self):
        self.assertEqual(st.infer_answer_type('Is there a pneumothorax?'), 'CLOSED')
        self.assertEqual(st.infer_answer_type('Are the lungs normal appearing?'), 'CLOSED')
        self.assertEqual(st.infer_answer_type('Is this an MRI or a CT?'), 'OPEN')
        self.assertEqual(st.infer_answer_type('What organ is shown?'), 'OPEN')
        self.assertEqual(st.infer_answer_type('Where is the lesion?'), 'OPEN')
        self.assertEqual(st.infer_answer_type('Besides the mass, are there other lesions?'), 'CLOSED')
        self.assertEqual(st.infer_answer_type('Anything abnormal in this image?'), 'CLOSED')
        self.assertEqual(st.infer_answer_type('What is seen, if any?'), 'OPEN')

    def test_parse_short(self):
        self.assertEqual(st.parse_short('Yes, there is.', 'CLOSED'), 'yes')
        self.assertEqual(st.parse_short('{"answer": "No"}', 'CLOSED'), 'no')
        self.assertIsNone(st.parse_short('uncertain', 'CLOSED'))
        self.assertEqual(st.parse_short('Answer: Left kidney.\nextra', 'OPEN'), 'Left kidney')
        self.assertEqual(st.parse_short('**Liver**', 'OPEN'), 'Liver')

    def test_parse_cot(self):
        text = 'The image shows a CT.\nAnswer: maybe later\nMore.\nAnswer: Yes.'
        self.assertEqual(st.parse_cot(text, 'CLOSED'), 'yes')
        self.assertIsNone(st.parse_cot('No final line here', 'OPEN'))
        self.assertEqual(st.parse_cot('Reasoning here. Answer: no', 'CLOSED'), 'no')
        self.assertEqual(st.parse_cot('Final Answer: The final answer is $\\boxed{no}$', 'CLOSED'), 'no')
        self.assertEqual(st.parse_cot('steps\nfinal answer: dark areas', 'OPEN'), 'dark areas')

    def test_visible_text(self):
        self.assertEqual(st.visible_text('<unused94>thinking<unused95> Yes'), 'Yes')
        self.assertIsNone(st.visible_text('<unused94>never ends'))

    def test_first_line_done(self):
        self.assertFalse(st.first_line_done('Lungs'))
        self.assertTrue(st.first_line_done('Lungs\nHeart'))
        self.assertFalse(st.first_line_done('\nLungs'))
        self.assertFalse(st.first_line_done('<unused94>thought\nstep 1\nstep 2'))
        self.assertTrue(st.first_line_done('<unused94>thought\nstep<unused95>yes\n'))
        self.assertFalse(st.first_line_done('answer\n'))
        self.assertTrue(st.first_line_done('answer\nno\n'))
        self.assertFalse(st.first_line_done('Final Answer:\n\n'))
        self.assertEqual(st.parse_short('answer\nLeft lung\n', 'OPEN'), 'Left lung')

    def test_repro_request(self):
        prompts = st.load_prompts()
        record = {'sample_id': 'x', 'question': 'Is the lung healthy?', 'image_path': 'img.jpg', 'image_sha256': 'h'}
        tokens = {s: 8 for s in ['R0', 'R0s']}
        r0 = st.build_request(record, 'R0', prompts, tokens)
        self.assertEqual(r0['instructions'], '')
        self.assertTrue(r0['image_first'] and r0['text'].startswith('Is the lung healthy? You may write out'))
        self.assertTrue(r0['text'].endswith('"Final Answer: X":'))
        self.assertEqual(st.build_request(record, 'R0s', prompts, tokens)['instructions'],
                         'You are a helpful medical assistant.')
        self.assertEqual(st.parse_stage('R0', 'The lungs look clear.\nFinal Answer: Yes', 'CLOSED'), 'yes')
        self.assertEqual(st.parse_stage('R0', 'Reasoning.\nFinal Answer: Left lung', 'OPEN'), 'Left lung')

    def test_native_harness_and_flip(self):
        prompts = st.load_prompts()
        record = {'sample_id': 'x', 'question': 'Where is the liver?', 'image_path': 'img.jpg', 'image_sha256': 'h'}
        tokens = {s: 8 for s in ['S1', 'S1F', 'S3_answer']}
        v6 = st.build_request(record, 'S1', prompts, tokens)
        self.assertNotIn('harness', v6)  # v6 requests unchanged, so v6 cache keys are unchanged
        nat = st.build_request(record, 'S1', prompts, tokens, harness='native')
        self.assertEqual(nat['instructions'], '')
        self.assertTrue(nat['image_first'] and nat['text'].startswith('Where is the liver?\n\n'))
        self.assertIn(v6['instructions'], nat['text'])
        s3 = st.build_request(record, 'S3_answer', prompts, tokens, previous='obs', harness='native')
        self.assertIn('Visual observations', s3['text'])
        self.assertEqual(st.build_request(record, 'S1F', prompts, tokens)['image_transform'], 'hflip')

    def test_majority_vote(self):
        self.assertEqual(st.majority_vote(['yes', 'No', 'no', None, 'yes']), 'yes')
        self.assertEqual(st.majority_vote(['no', 'yes', 'no']), 'no')
        self.assertIsNone(st.majority_vote([None, None]))

    def test_requests_use_allowlist(self):
        prompts = st.load_prompts()
        record = {'sample_id': 'x', 'question': 'Is it normal?', 'image_path': 'img.jpg', 'image_sha256': 'h',
                  'answer_type': 'OPEN', 'question_type': 'ABN'}
        tokens = {s: 8 for s in ['S0', 'S1', 'S2', 'S3_observe', 'S3_answer', 'S4', 'C0']}
        req = st.build_request(record, 'S1', prompts, tokens)
        self.assertEqual(req['text'], '{"question": "Is it normal?"}')
        self.assertIn('"yes" or "no"', req['instructions'])  # routed by question text, not the OPEN label
        self.assertIsNone(st.build_request(record, 'C0', prompts, tokens)['image_path'])
        s3 = st.build_request(record, 'S3_answer', prompts, tokens, previous='obs')
        self.assertIn('visual_observations', s3['text'])
        self.assertEqual(s3['image_path'], 'img.jpg')
        for r in [req, s3]:
            self.assertNotIn('{answer_format}', r['instructions'])


class DataTests(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(prepare_data.vqarad_group('MODALITY'), 'global')
        self.assertEqual(prepare_data.vqarad_group('POS, PRES'), 'local')
        self.assertEqual(prepare_data.vqarad_group('OTHER'), 'knowledge')
        self.assertEqual(prepare_data.slake_group('Organ', 'vqa'), 'global')
        self.assertEqual(prepare_data.slake_group('Organ', 'kg'), 'knowledge')

    def test_stratified_sample_deterministic(self):
        rows = [{'sample_id': f'q{i}', 'answer_type': 'CLOSED' if i % 3 else 'OPEN', 'qtype_group': 'local'}
                for i in range(50)]
        a = prepare_data.stratified_sample(rows, 12)
        self.assertEqual(a, prepare_data.stratified_sample(rows, 12))
        self.assertEqual(len(a), 12)

    def test_vqarad_manifests(self):
        data = ROOT/'data/vqarad'
        rows = {r['sample_id']: r for r in read_jsonl(data/'inputs.jsonl')}
        dev = [rows[i] for i in read_json(data/'manifests/dev.json')['sample_ids']]
        test = [rows[i] for i in read_json(data/'manifests/test.json')['sample_ids']]
        untouched = read_json(data/'manifests/test_untouched.json')['sample_ids']
        prepare_data.check_disjoint(dev, test)
        self.assertEqual((len(dev), len(test), len(untouched)), (200, 451, 351))
        v1_eval = set(read_json(prepare_data.V1/'pilot_manifests/evaluation.json')['sample_ids'])
        self.assertFalse(v1_eval & set(untouched))
        self.assertTrue(all(r['split'] == 'train' for r in dev))


class PipelineTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(ROOT/'scripts/run_strategies.py'), *args],
                              cwd=ROOT, capture_output=True, text=True)

    def test_fake_end_to_end_and_test_gate(self):
        run_id = 'unittest-' + uuid.uuid4().hex[:8]
        try:
            res = self.run_cli('--config', 'configs/medgemma-4b.yaml', '--dataset', 'vqarad', '--manifest', 'dev',
                               '--strategies', ','.join(st.V2_STRATEGIES), '--run-id', run_id, '--limit', '4',
                               '--fake-model')
            self.assertEqual(res.returncode, 0, res.stderr)
            preds = read_jsonl(ROOT/'runs'/run_id/'predictions.jsonl')
            self.assertEqual(len(preds), 4 * len(st.V2_STRATEGIES))
            self.assertTrue(all(p['status'] == 'completed' for p in preds))
            self.assertEqual(sum(len(p['stages']) for p in preds if p['strategy'] == 'S4'), 4 * 5)
            s1 = [p['stages'][0] for p in preds if p['strategy'] == 'S1' and p['inferred_answer_type'] == 'CLOSED']
            self.assertTrue(s1 and all(set(s['yes_no_logprobs']) == {'image', 'no_image'} for s in s1))
            # Resume: nothing new is appended.
            self.run_cli('--config', 'configs/medgemma-4b.yaml', '--dataset', 'vqarad', '--manifest', 'dev',
                         '--strategies', ','.join(st.V2_STRATEGIES), '--run-id', run_id, '--limit', '4', '--fake-model')
            self.assertEqual(len(read_jsonl(ROOT/'runs'/run_id/'predictions.jsonl')), len(preds))
            # Test manifest refused without a signed-off dev run.
            res = self.run_cli('--config', 'configs/medgemma-4b.yaml', '--dataset', 'vqarad', '--manifest', 'test',
                               '--strategies', ','.join(st.V2_STRATEGIES), '--run-id', run_id + '-t',
                               '--dev-run', run_id, '--fake-model')
            self.assertNotEqual(res.returncode, 0)
            self.assertIn('dev_signoff', res.stderr)
            self.assertFalse((ROOT/'runs'/(run_id + '-t')).exists())
        finally:
            shutil.rmtree(ROOT/'runs'/run_id, ignore_errors=True)
            shutil.rmtree(ROOT/'runs'/(run_id + '-t'), ignore_errors=True)


class ScoreTests(unittest.TestCase):
    def test_strict_and_bootstrap(self):
        self.assertEqual(score.strict_norm(' Yes. '), 'yes')
        inputs = {f'q{i}': {'image_id': f'i{i // 2}', 'answer_type': 'CLOSED', 'qtype_group': 'local',
                            'question_type': 'PRES'} for i in range(6)}
        refs = {k: 'Yes' for k in inputs}
        preds = [{'sample_id': k, 'strategy': s, 'status': 'completed', 'answer': a,
                  'inferred_answer_type': 'CLOSED'} for k in inputs for s, a in [('S0', 'no'), ('S1', 'yes')]]
        rows = score.score_rows(preds, inputs, refs)
        d = score.paired_bootstrap(rows, 'S1', 'S0', n_boot=200)
        self.assertEqual(d['difference'], 1.0)
        self.assertEqual(d['n_images'], 3)


class AnalysisTests(unittest.TestCase):
    def test_calibration_summary(self):
        lp = lambda y, n: {'yes': y, 'Yes': -50.0, 'no': n, 'No': -50.0}
        self.assertAlmostEqual(calibration.log_odds(lp(-0.1, -2.4)), 2.3, places=2)
        rows = []
        for i, (li, ln, gold) in enumerate([(3, 0, 'yes'), (2, 2, 'yes'), (-1, 1, 'no'), (0.5, -0.5, 'no')]):
            rows.append({'sample_id': str(i), 'image_id': str(i), 'gold': gold, 'logit_img': li, 'logit_noimg': ln,
                         'evidence': li - ln, 'p_img': calibration.sigmoid(li), 'p_noimg': calibration.sigmoid(ln)})
        img = calibration.summarize(rows, 'image')
        self.assertEqual(img['accuracy'], 0.75)
        cor = calibration.summarize(rows, 'corrected')  # evidence 3, 0, -2, 1 -> yes, yes, no, yes
        self.assertEqual(cor['accuracy'], 0.75)
        self.assertEqual(img['risk_coverage'][-1]['coverage'], 1.0)
        self.assertTrue(0 <= img['ece'] <= 1 and 0 <= img['aurc'] <= 1)
        tied = calibration.summarize([dict(r, p_img=0.9) for r in rows], 'image')
        self.assertEqual(len(tied['risk_coverage']), 1)  # all tied -> one step


if __name__ == '__main__':
    unittest.main()
