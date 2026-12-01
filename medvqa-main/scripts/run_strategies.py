"""Run prompting strategies with a local Hugging Face VLM.

One run = one model x one dataset manifest x a list of strategies. Every stage result is
cached by a content hash, so an interrupted job resumes without repeating finished calls.
Test manifests require a signed-off dev run with an identical frozen protocol.
--sample-seed runs every stage with temperature sampling (seed per question and stage);
B3 reads the describer's guides from another run (--descriptions).
"""
import argparse
import platform
import time
from pathlib import Path

import yaml

import strategies as st
from common import PROJECT, ROOT, append_jsonl, digest, freeze_json, now, read_json, read_jsonl, sha, write_json


class CacheMiss(BaseException):
    """Raised by CacheOnlyModel; a BaseException so that call() does not record it as a runtime failure."""


class CacheOnlyModel:
    """Rebuild a run under a new protocol from cached calls only (no GPU, no model load). Any miss aborts the run."""
    def generate(self, req, sampling=None, stop_at_first_line=False):
        raise CacheMiss('cache miss for stage ' + req['stage'])

    score = generate


class HFModel:
    def __init__(self, cfg):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.dtype = getattr(torch, cfg['dtype'])
        self.processor = AutoProcessor.from_pretrained(cfg['model'], revision=cfg['revision'])
        # Cap per-GPU weight memory so activations (vision tower, KV cache) fit beside the weights.
        max_memory = {i: f"{cfg['max_memory_per_gpu_gib']}GiB" for i in range(torch.cuda.device_count())}
        self.model = AutoModelForImageTextToText.from_pretrained(
            cfg['model'], revision=cfg['revision'], dtype=self.dtype, device_map=cfg['device_map'],
            max_memory=max_memory)
        self.model.eval()
        self.generation = cfg.get('generation_kwargs') or {}

    def inputs(self, req):
        from PIL import Image
        user = [{'type': 'text', 'text': req['text']}]
        if req['image_path']:
            img = Image.open(PROJECT/req['image_path']).convert('RGB')
            if req.get('image_transform') == 'hflip':
                from PIL import ImageOps
                img = ImageOps.mirror(img)
            image = {'type': 'image', 'image': img}
            user = [image] + user if req.get('image_first') else user + [image]
            if req.get('extra_image_path'):  # guidance crop, right after the full image
                user.insert(1, {'type': 'image', 'image': Image.open(PROJECT/req['extra_image_path']).convert('RGB')})
        messages = [{'role': 'user', 'content': user}]
        if req['instructions']:  # R0 reproduces the report's MedGemma prompt, which has no system message
            messages.insert(0, {'role': 'system', 'content': [{'type': 'text', 'text': req['instructions']}]})
        inputs = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors='pt').to(self.model.device)
        if 'pixel_values' in inputs:
            inputs['pixel_values'] = inputs['pixel_values'].to(self.dtype)
        return inputs

    def generate(self, req, sampling=None, stop_at_first_line=False):
        from transformers import StoppingCriteria, StoppingCriteriaList
        inputs = self.inputs(req)
        n_in = inputs['input_ids'].shape[-1]
        kwargs = dict(self.generation, max_new_tokens=req['max_new_tokens'], do_sample=False)
        if sampling:
            self.torch.manual_seed(sampling['seed'])
            kwargs.update(do_sample=True, temperature=sampling['temperature'], top_p=sampling['top_p'])
        if stop_at_first_line:
            decode, torch = self.processor.decode, self.torch

            class FirstLine(StoppingCriteria):
                def __call__(self, input_ids, scores, **kw):
                    done = st.first_line_done(decode(input_ids[0][n_in:], skip_special_tokens=True))
                    return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)
            kwargs['stopping_criteria'] = StoppingCriteriaList([FirstLine()])
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, **kwargs)
        new = out[0][n_in:]
        return self.processor.decode(new, skip_special_tokens=True), {'input_tokens': int(n_in),
                                                                       'output_tokens': int(new.shape[-1])}

    def score(self, req, candidates):
        """Log-probability of each candidate as the direct answer (teacher forcing after the prompt)."""
        inputs = self.inputs(req)
        n_in = inputs['input_ids'].shape[-1]
        out = {}
        for cand in candidates:
            ids = self.processor.tokenizer(cand, add_special_tokens=False, return_tensors='pt')['input_ids']
            ids = ids.to(inputs['input_ids'].device)
            # Extend every per-token tensor (input_ids, attention_mask, token_type_ids, mm_token_type_ids, ...).
            # Qwen2.5-VL returns extra per-token masks; extending only token_type_ids broke it (smoke).
            full = dict(inputs)
            for k, v in inputs.items():
                if hasattr(v, 'dim') and v.dim() == 2 and v.shape == inputs['input_ids'].shape:
                    pad = ids if k == 'input_ids' else (self.torch.ones_like(ids) if k == 'attention_mask'
                                                        else self.torch.zeros_like(ids))
                    full[k] = self.torch.cat([v, pad.to(v.dtype)], dim=1)
            with self.torch.inference_mode():
                logits = self.model(**full).logits[0, n_in - 1:-1].float()
            logp = self.torch.log_softmax(logits, dim=-1).gather(1, ids[0][:, None]).sum()
            out[cand] = float(logp)
        return out


def cache_identity(req, cfg, sample_id, sampling=None):
    """(cache key, stop at first line, yes/no scoring) for one model call; also used to seed caches."""
    ident = {'sample_id': sample_id, 'request': req, 'model': cfg['model'], 'revision': cfg['revision'],
             'dtype': cfg['dtype'], 'generation_kwargs': cfg.get('generation_kwargs'), 'sampling': sampling}
    stop = bool(cfg.get('stop_short_answers_at_first_line')) and req['stage'] in st.SHORT_STAGES
    score = bool(cfg.get('yes_no_scoring')) and req['stage'] in ('S1', 'S1F') and req['inferred_answer_type'] == 'CLOSED'
    # Added to the key only where they apply, so unaffected stages keep their earlier cache keys.
    if stop:
        ident['stop_at_first_line'] = True
    if score:
        ident['yes_no_scoring'] = st.YES_NO_CANDIDATES
    return digest(ident), stop, score


def call(model, req, cfg, run_dir, sample_id, sampling=None):
    key, stop, score = cache_identity(req, cfg, sample_id, sampling)
    cache = run_dir/'cache'/(key + '.json')
    if cache.exists():
        return dict(read_json(cache), cache_hit=True)
    if req['image_path'] and sha(PROJECT/req['image_path']) != req['image_sha256']:
        raise ValueError('Image checksum changed: ' + req['image_path'])
    if req.get('extra_image_path') and sha(PROJECT/req['extra_image_path']) != req['extra_image_sha256']:
        raise ValueError('Crop checksum changed: ' + req['extra_image_path'])
    append_jsonl(run_dir/'requests.jsonl', {'time': now(), 'sample_id': sample_id, 'cache_key': key,
                                             'request': req, 'sampling': sampling})
    start = time.monotonic()
    try:
        text, usage = model.generate(req, sampling, stop_at_first_line=stop)
        # Direct-answer yes/no log-probabilities with and without the image (same prompt), for the
        # prior-correction / evidence-strength analysis. Does not change the generated answer.
        yes_no = {'image': model.score(req, st.YES_NO_CANDIDATES),
                  'no_image': model.score(dict(req, image_path=None, image_sha256=None), st.YES_NO_CANDIDATES)
                  } if score else None
    except Exception as e:  # recorded, never retried silently
        return {'status': 'runtime_failure', 'stage': req['stage'], 'cache_key': key, 'answer': None,
                'errors': [{'type': type(e).__name__, 'message': str(e)[:500]}]}
    truncated = usage['output_tokens'] >= req['max_new_tokens'] and not (stop and st.first_line_done(text))
    visible = st.visible_text(text)
    answer = st.parse_stage(req['stage'], visible, req['inferred_answer_type']) if visible is not None else None
    # S3_observe may be cut at the cap: stage 2 still sees the image, so the truncated text is passed on
    # (flagged by `truncated`). Rule set on dev (v2), where MedGemma ignored the 120-word limit.
    free_text = req['stage'] in ('S0', 'C0', 'C0n', 'S2', 'R0', 'R0s', 'B5', 'B3m') or req['stage'].startswith('P2.')
    if visible is None or (truncated and free_text):
        status = 'incomplete'  # unfinished thought, or a free-text answer stage that hit the token cap
    elif answer is None:
        status = 'parse_failure'
    else:
        status = 'completed'
    result = {'status': status, 'stage': req['stage'], 'cache_key': key, 'answer': answer if status == 'completed' else None,
              'visible_text': visible, 'generated_text': text, 'truncated': truncated, 'usage': usage,
              'runtime_seconds': round(time.monotonic() - start, 3), 'sampling': sampling, 'errors': [],
              'stopped_at_first_line': stop, 'yes_no_logprobs': yes_no, 'cache_hit': False,
              **st.stage_extras(req['stage'], visible, req['inferred_answer_type'])}
    write_json(cache, result)
    return result


def stage_sampling(sampling, sample_id, stage):
    """Per-call sampling settings for seeded runs: a reproducible seed per (question, stage, run seed)."""
    if not sampling:
        return None
    return {'temperature': sampling['temperature'], 'top_p': sampling['top_p'],
            'seed': int(digest([sample_id, stage, sampling['seed']])[:8], 16)}


def run_strategy(record, strategy, cfg, prompts, model, run_dir, harness='v6', sampling=None, descriptions=None):
    tokens = cfg['max_new_tokens']
    if strategy == 'S4':
        sc = cfg['self_consistency']
        req = st.build_request(record, 'S4', prompts, tokens, harness=harness)
        stages = [call(model, req, cfg, run_dir, record['sample_id'],
                       {'temperature': sc['temperature'], 'top_p': sc['top_p'],
                        'seed': int(digest([record['sample_id'], k])[:8], 16)}) for k in range(sc['k'])]
        answer = st.majority_vote([s['answer'] for s in stages])
        status = 'completed' if answer is not None else 'parse_failure'
        return status, answer, stages
    stages, previous = [], None
    if strategy == 'B3':
        previous = (descriptions or {}).get(record['sample_id'])
        if previous is None:
            return 'missing_description', None, []
    for stage in st.STAGES[strategy]:
        result = call(model, st.build_request(record, stage, prompts, tokens, previous, harness), cfg, run_dir,
                      record['sample_id'], stage_sampling(sampling, record['sample_id'], stage))
        stages.append(result)
        if result['status'] != 'completed':
            return result['status'], None, stages
        previous = result['answer']
    return 'completed', stages[-1]['answer'], stages


def protocol(cfg, prompts, strategies, harness='v6', sampling=None, describer=None):
    """Everything a test run must share with its dev run. The sampling seed itself and the describer's
    guide file are not in it (they differ between dev and test); they are recorded in freeze.json."""
    extra = {} if harness == 'v6' else {'harness': harness}  # the v6 protocol dict keeps its shape
    if sampling:
        extra['sampling'] = {'temperature': sampling['temperature'], 'top_p': sampling['top_p']}
    if describer:
        extra['describer_protocol_sha256'] = describer
    return {'config': cfg, 'prompts': st.protocol_prompts(prompts, strategies), 'strategies': strategies, **extra,
            'runner_sha256': sha(Path(__file__)), 'strategies_sha256': sha(ROOT/'scripts/strategies.py')}


def check_dev_gate(dev_run, proto, dataset):
    """A test run must reuse exactly the protocol of a dev run that a person has signed off."""
    dev = ROOT/'runs'/(dev_run or '')
    if not dev_run or not (dev/'freeze.json').exists():
        raise ValueError('Test manifests require --dev-run with a finished dev run')
    frozen = read_json(dev/'freeze.json')
    if frozen['protocol'] != proto or frozen['dataset'] != dataset or not frozen['manifest_name'].startswith('dev'):
        raise ValueError('Dev run protocol differs from this run')
    if not (dev/'dev_signoff.json').exists():
        raise ValueError('Dev run has no dev_signoff.json; inspect it and run scripts/signoff_dev.py first')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, help='Model config, e.g. configs/medgemma-4b.yaml')
    ap.add_argument('--dataset', required=True, choices=['vqarad', 'slake', 'pathvqa'])
    ap.add_argument('--manifest', required=True, help='Manifest name, e.g. dev, test, test_untouched')
    ap.add_argument('--strategies', default='S0,S1,C0')
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--dev-run', help='Signed-off dev run, required for non-dev manifests')
    ap.add_argument('--waive-dev-gate', metavar='REASON',
                    help='Run a test manifest without a signed-off dev run (decided by the user; the reason is '
                         'recorded in the protocol, so the run is marked as ungated). Added 2026-11-28 for C0n.')
    ap.add_argument('--limit', type=int, help='Only the first N questions (smoke tests)')
    ap.add_argument('--harness', default='v6', choices=st.HARNESSES)
    ap.add_argument('--sample-seed', type=int, help='Temperature sampling with this run seed (seeds 1/2/3)')
    ap.add_argument('--temperature', type=float, default=0.7)
    ap.add_argument('--top-p', type=float, default=0.95)
    ap.add_argument('--descriptions', help='Run ID of the describer run (strategy D) on the same manifest, for B3')
    ap.add_argument('--fake-model', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--cache-only', action='store_true',
                    help='Use only cached calls (seed the cache first with seed_cache.py); abort on any miss')
    args = ap.parse_args()
    if Path(args.run_id).name != args.run_id:
        raise ValueError('Run ID must be a single directory name')
    strategies = args.strategies.split(',')
    if not set(strategies) <= set(st.STRATEGIES):
        raise ValueError('Unknown strategy in ' + args.strategies)
    cfg = yaml.safe_load((ROOT/args.config).read_text())
    if not cfg.get('revision'):
        raise ValueError('Pin the model revision before running')
    prompts = st.load_prompts()
    sampling = None
    if args.sample_seed is not None:
        if 'S4' in strategies:
            raise ValueError('S4 has its own sampling; do not combine it with --sample-seed')
        sampling = {'temperature': args.temperature, 'top_p': args.top_p, 'seed': args.sample_seed}
    descriptions, describer = None, None
    if 'B3' in strategies:
        if not args.descriptions:
            raise ValueError('B3 needs --descriptions <describer run ID>')
        drun = ROOT/'runs'/args.descriptions
        dfreeze = read_json(drun/'freeze.json')
        if not (drun/'status.json').exists():
            raise ValueError('Describer run has not finished; its guide file must be final before B3 starts')
        if dfreeze['dataset'] != args.dataset or dfreeze['manifest_name'] != args.manifest:
            raise ValueError('Describer run must cover the same dataset and manifest')
        descriptions = {r['sample_id']: r['answer'] for r in read_jsonl(drun/'predictions.jsonl')
                        if r['strategy'] == 'D' and r['status'] == 'completed'}
        describer = digest(dfreeze['protocol'])
    proto = protocol(cfg, prompts, strategies, args.harness, sampling, describer)
    if args.waive_dev_gate:
        proto['dev_gate_waived'] = args.waive_dev_gate
    data = ROOT/'data'/args.dataset
    manifest = read_json(data/'manifests'/(args.manifest + '.json'))
    if not args.manifest.startswith('dev') and not args.waive_dev_gate:
        check_dev_gate(args.dev_run, proto, args.dataset)
    ids = manifest['sample_ids'][:args.limit] if args.limit else manifest['sample_ids']
    records = {r['sample_id']: r for r in read_jsonl(data/'inputs.jsonl')}
    if args.fake_model:
        from fake_model import FakeModel
        model, env = FakeModel(), {'fake_model': True}
    elif args.cache_only:
        model, env = CacheOnlyModel(), {'cache_only': True}
    else:
        import torch
        import transformers
        env = {'python': platform.python_version(), 'torch': torch.__version__,
               'transformers': transformers.__version__, 'cuda': torch.version.cuda, 'host': platform.node(),
               'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
        model = HFModel(cfg)
    run_dir = ROOT/'runs'/args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    freeze_json(run_dir/'freeze.json', {'protocol': proto, 'dataset': args.dataset, 'manifest_name': args.manifest,
                                         'sample_ids': ids, 'inputs_sha256': sha(data/'inputs.jsonl'),
                                         'dev_run': args.dev_run, 'sample_seed': args.sample_seed,
                                         'descriptions_run': args.descriptions,
                                         'descriptions_sha256': sha(ROOT/'runs'/args.descriptions/'predictions.jsonl')
                                         if args.descriptions else None})
    write_json(run_dir/'environment.json', dict(env, time=now()))
    pred_path = run_dir/'predictions.jsonl'
    done = {(r['sample_id'], r['strategy']) for r in read_jsonl(pred_path)} if pred_path.exists() else set()
    for sid in ids:
        for strategy in strategies:
            if (sid, strategy) in done:
                continue
            status, answer, stages = run_strategy(records[sid], strategy, cfg, prompts, model, run_dir, args.harness,
                                                  sampling, descriptions)
            append_jsonl(pred_path, {'sample_id': sid, 'strategy': strategy, 'model': cfg['model'],
                                     'status': status, 'answer': answer,
                                     'inferred_answer_type': st.infer_answer_type(records[sid]['question']),
                                     'stages': stages, 'time': now()})
            print(sid, strategy, status, repr((answer or '')[:60]), flush=True)
    write_json(run_dir/'status.json', {'status': 'finished_with_records', 'finished_at': now(),
                                       'note': 'Finished does not imply every record completed; inspect statuses.'})


if __name__ == '__main__':
    main()
