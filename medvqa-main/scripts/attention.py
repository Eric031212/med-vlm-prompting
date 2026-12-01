"""Last-layer attention heatmaps over image patches, and the "looked right / answered right" 2x2 on SLAKE.

For each record of a finished run, the exact request is rebuilt (same prompts, harness and caps; checked
against the stored cache key) and the model's recorded output is teacher-forced in one forward pass with
eager attention. From the query positions that emit the answer tokens, attention to the image tokens is
averaged over heads and answer tokens: in the last layer (primary) and, as a sensitivity check,
over the last 4 layers. Image tokens are mapped to the patch grid:
  - Gemma 3 / MedGemma: 256 soft tokens = 16 x 16 grid over the square-resized image;
  - Qwen2.5-VL family: image_grid_thw (t, h, w) in 14-px patches, 2 x 2 merge -> (h/2) x (w/2) grid.
Both grids cover the whole image (no padding), so a grid cell maps to a fixed rectangle of the original.

Target region (SLAKE only): bounding boxes from imgs/<id>/detection.json, [x, y, w, h] in pixels.
"looked right" = attention mass inside the target boxes / their area fraction > 1 (more than uniform).
The target rule (`targets`) and the threshold are fixed on dev.

  python scripts/attention.py --run-id gemma3-4b-slake-dev-v3 --strategy S1 --config configs/gemma3-4b.yaml
"""
import argparse
import re
from pathlib import Path

from common import PROJECT, ROOT, append_jsonl, now, read_json, read_jsonl, write_json

LESION_LABELS = {'brain edema', 'brain non-enhancing tumor', 'brain enhancing tumor', 'liver cancer', 'kidney cancer',
                 'lung cancer', 'cardiomegaly', 'atelectasis', 'pneumonia', 'nodule', 'mass', 'effusion',
                 'pneumothorax', 'infiltrate'}
LESION_WORDS = ('abnormal', 'lesion', 'disease', 'tumor', 'tumour', 'cancer', 'mass', 'nodule', 'edema', 'effusion')
ORGAN_QUESTION = re.compile(r'\b(which|what) (organ|organs|part)\b', re.I)
ALIASES = {'lungs': 'lung', 'kidneys': 'kidney', 'eyes': 'eye', 'ears': 'ear', 'brainstem': 'brain stem',
           'bowel': 'small bowel', 'intestine': 'small bowel', 'femoral heads': 'femoral head'}


def words(text):
    t = ' ' + re.sub(r'[^a-z ]', ' ', text.casefold()) + ' '
    for a, b in ALIASES.items():
        t = t.replace(' ' + a + ' ', ' ' + b + ' ')
    return ' '.join(t.split())


def contains(text, phrase):
    return re.search(r'\b' + re.escape(phrase) + r'\b', text) is not None


def targets(question, detections, answer=None):
    """(labels, rule) for the region a question is about, from the image's detection labels.

    1. labels named in full in the question ("left lung");
    2. else labels whose organ word is in the question ("lung" -> left and right lung);
    3. else, for lesion questions ("where is the abnormality"), all lesion labels;
    4. else, for "which organ ..." questions, labels named by the reference answer (analysis only, never model input).
    Returns ([], 'none') when no rule applies; such questions are left out of the 2x2.
    """
    q = words(question)
    labels = sorted({l for d in detections for l in d})
    full = [l for l in labels if contains(q, words(l))]
    if full:
        return full, 'full_label'
    base = [l for l in labels if contains(q, words(l).split()[-1]) and words(l) not in LESION_LABELS]
    if base:
        return base, 'organ_word'
    if any(w in q for w in LESION_WORDS):
        lesions = [l for l in labels if words(l) in LESION_LABELS]
        if lesions:
            return lesions, 'lesion_question'
    if answer and ORGAN_QUESTION.search(question):
        a = words(answer)
        named = [l for l in labels if contains(a, words(l)) or contains(a, words(l).split()[-1])]
        if named:
            return named, 'answer_organ'
    return [], 'none'


def boxes_for(labels, detections):
    return [box for d in detections for l, box in d.items() if l in labels]


def cell_coverage(boxes, grid_h, grid_w, img_w, img_h):
    """Fraction of each grid cell covered by the union of boxes (rasterised at 4x4 sub-samples per cell)."""
    sub = 4
    cov = [[0.0] * grid_w for _ in range(grid_h)]
    for i in range(grid_h):
        for j in range(grid_w):
            hit = 0
            for a in range(sub):
                for b in range(sub):
                    x = (j + (b + 0.5) / sub) * img_w / grid_w
                    y = (i + (a + 0.5) / sub) * img_h / grid_h
                    hit += any(bx <= x <= bx + bw and by <= y <= by + bh for bx, by, bw, bh in boxes)
            cov[i][j] = hit / sub / sub
    return cov


def inside_ratio(grid, cov):
    """(mass inside the region, area fraction, ratio). grid: attention over cells, any scale."""
    total = sum(map(sum, grid))
    if total <= 0:
        return None, None, None
    mass = sum(g * c for gr, cr in zip(grid, cov) for g, c in zip(gr, cr)) / total
    area = sum(map(sum, cov)) / (len(cov) * len(cov[0]))
    return mass, area, (mass / area if area > 0 else None)


class AttentionModel:
    """HF model with eager attention; reuses the runner's chat-template packing (HFModel.inputs)."""

    def __init__(self, cfg):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from run_strategies import HFModel
        self.torch, self.cfg = torch, cfg
        self.dtype = getattr(torch, cfg['dtype'])
        self.processor = AutoProcessor.from_pretrained(cfg['model'], revision=cfg['revision'])
        max_memory = {i: f"{cfg['max_memory_per_gpu_gib']}GiB" for i in range(torch.cuda.device_count())}
        self.model = AutoModelForImageTextToText.from_pretrained(
            cfg['model'], revision=cfg['revision'], dtype=self.dtype, device_map=cfg['device_map'],
            max_memory=max_memory, attn_implementation='eager')
        self.model.eval()
        self.inputs = HFModel.inputs.__get__(self)
        mc = self.model.config
        self.image_token_id = getattr(mc, 'image_token_id', None) or getattr(mc, 'image_token_index')

    def grid(self, inputs, n_image):
        if 'image_grid_thw' in inputs:  # Qwen2.5-VL family
            t, h, w = [int(v) for v in inputs['image_grid_thw'][0]]
            gh, gw = h // 2, w // 2
            if t * gh * gw != n_image:
                raise ValueError(f'Qwen grid {t}x{gh}x{gw} != {n_image} image tokens')
            return gh, gw
        side = int(round(n_image ** 0.5))
        if side * side != n_image:
            raise ValueError(f'{n_image} image tokens are not a square grid')
        return side, side

    def heatmaps(self, req, generated_text):
        torch = self.torch
        inputs = self.inputs(req)
        n_in = inputs['input_ids'].shape[-1]
        ans = self.processor.tokenizer(generated_text, add_special_tokens=False, return_tensors='pt')['input_ids']
        ans = ans.to(inputs['input_ids'].device)
        if ans.shape[-1] == 0:
            return None
        full = dict(inputs)
        for k, v in inputs.items():  # extend every per-token tensor, as in HFModel.score
            if hasattr(v, 'dim') and v.dim() == 2 and v.shape == inputs['input_ids'].shape:
                pad = ans if k == 'input_ids' else (torch.ones_like(ans) if k == 'attention_mask' else torch.zeros_like(ans))
                full[k] = torch.cat([v, pad.to(v.dtype)], dim=1)
        with torch.inference_mode():
            out = self.model(**full, output_attentions=True, use_cache=False)
        ids = full['input_ids'][0]
        image_pos = (ids == self.image_token_id).nonzero().flatten()
        gh, gw = self.grid(inputs, len(image_pos))
        # Query positions that emit answer tokens 1..m are n_in-1 .. n_in+m-2.
        q = torch.arange(n_in - 1, n_in - 1 + ans.shape[-1], device=ids.device)
        maps = {}
        for name, layers in [('last', out.attentions[-1:]), ('last4', out.attentions[-4:])]:
            acc, share = None, 0.0
            for att in layers:
                a = att[0].float().mean(0)                      # heads -> [T, T]
                rows = a.index_select(0, q.to(a.device))        # [m, T]
                img = rows[:, image_pos.to(a.device)].mean(0)   # [n_image]
                share += float(img.sum() / rows.sum(-1).mean()) / len(layers)
                acc = img if acc is None else acc + img
            acc = (acc / acc.sum()).reshape(gh, gw).cpu()
            maps[name] = {'grid': acc.tolist(), 'image_share': share}
        return {'grid_shape': [gh, gw], 'n_prompt_tokens': int(n_in), 'n_answer_tokens': int(ans.shape[-1]), 'maps': maps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--strategy', required=True, help='Single-stage strategy whose recorded output is used, e.g. S1')
    ap.add_argument('--config', required=True)
    ap.add_argument('--source', default=str(ROOT), help='Experiment folder holding the run')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--all', action='store_true', help='Also questions without a target region')
    args = ap.parse_args()
    import yaml
    import strategies as st
    source = Path(args.source).resolve()
    run = source/'runs'/args.run_id
    freeze = read_json(run/'freeze.json')
    cfg = yaml.safe_load((ROOT/args.config).read_text())
    if cfg['model'] != freeze['protocol']['config']['model'] or cfg['revision'] != freeze['protocol']['config']['revision']:
        raise SystemExit('Config model/revision differs from the run')
    if len(st.STAGES[args.strategy]) != 1:
        raise SystemExit('Heatmaps support single-stage strategies only')
    stage = st.STAGES[args.strategy][0]
    prompts = freeze['protocol']['prompts']
    harness = freeze['protocol'].get('harness', 'v6')
    inputs = {r['sample_id']: r for r in read_jsonl(source/'data'/freeze['dataset']/'inputs.jsonl')}
    refs = {r['sample_id']: r['answer'] for r in read_jsonl(source/'data'/freeze['dataset']/'references.jsonl')}
    preds = [p for p in read_jsonl(run/'predictions.jsonl') if p['strategy'] == args.strategy and p['stages']]
    todo = []
    for p in preds:
        rec = inputs[p['sample_id']]
        det_path = PROJECT/Path(rec['image_path']).parent/'detection.json'
        dets = read_json(det_path) if det_path.exists() else []
        labels, rule = targets(rec['question'], dets, refs[p['sample_id']])
        if labels or args.all:
            todo.append((p, rec, dets, labels, rule))
    todo = todo[:args.limit] if args.limit else todo
    out_dir = ROOT/'attention'/f'{args.run_id}__{args.strategy}'
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir/'meta.json', {'run_id': args.run_id, 'source': str(run), 'strategy': args.strategy,
                                     'config': cfg, 'n_selected': len(todo), 'created_at': now()})
    rows_path = out_dir/'rows.jsonl'
    done = {r['sample_id'] for r in read_jsonl(rows_path)} if rows_path.exists() else set()
    # Requests as the run logged them (absent for cache entries seeded from an earlier run).
    logged = {r['cache_key']: r['request'] for r in read_jsonl(run/'requests.jsonl')} if (run/'requests.jsonl').exists() else {}
    model = AttentionModel(cfg)
    from PIL import Image
    for p, rec, dets, labels, rule in todo:
        if p['sample_id'] in done:
            continue
        s = p['stages'][0]
        req = st.build_request(rec, stage, prompts, cfg['max_new_tokens'], harness=harness)
        row = {'sample_id': p['sample_id'], 'status': p['status'], 'answer': p['answer'], 'reference': refs[p['sample_id']],
               'target_labels': labels, 'target_rule': rule, 'time': now()}
        try:
            res = model.heatmaps(req, s.get('generated_text') or '')
        except Exception as e:  # recorded, never retried silently
            append_jsonl(rows_path, dict(row, error=f'{type(e).__name__}: {str(e)[:300]}'))
            continue
        if res is None:
            append_jsonl(rows_path, dict(row, error='empty output'))
            continue
        w, h = Image.open(PROJECT/rec['image_path']).size
        cov = cell_coverage(boxes_for(labels, dets), *res['grid_shape'], w, h) if labels else None
        for name, m in res['maps'].items():
            mass, area, ratio = inside_ratio(m['grid'], cov) if cov else (None, None, None)
            m.update(mass_in_target=mass, target_area_fraction=area, inside_ratio=ratio)
        write_json(out_dir/'maps'/(p['sample_id'] + '.json'), dict(res, image_size=[w, h]))
        append_jsonl(rows_path, dict(row, grid_shape=res['grid_shape'], n_answer_tokens=res['n_answer_tokens'],
                                     request_matches_run=(req == logged[s['cache_key']]) if s.get('cache_key') in logged else None,
                                     **{f'{k}_{n}': m[k] for n, m in res['maps'].items()
                                        for k in ['image_share', 'mass_in_target', 'target_area_fraction', 'inside_ratio']}))
        print(p['sample_id'], rule, labels, 'ratio_last=%s' % res['maps']['last']['inside_ratio'], flush=True)
    write_json(out_dir/'status.json', {'status': 'finished', 'finished_at': now()})


if __name__ == '__main__':
    main()
