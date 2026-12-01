"""Crops for the attention-guidance strategies G_target / G_placebo (SLAKE only).

For each question with a target region (attention.targets), except rule 'answer_organ', whose target is derived
from the reference answer and would leak it:
  - target crop: union of the target boxes, padded by 20% per side, kept at least 1/8 of the image side;
  - placebo crop: the same rectangle rotated 180 degrees about the image centre.
This is an oracle upper bound: the target comes from dataset annotations, not from the model.
Writes data/slake/crops/<sample_id>_{target,placebo}.png, crops/index.jsonl and manifests <name>_guided.json.

  python scripts/make_crops.py dev test
"""
import sys

from PIL import Image

from attention import boxes_for, targets
from common import PROJECT, ROOT, read_json, read_jsonl, write_json, write_jsonl
from pathlib import Path

DATA = ROOT/'data'/'slake'


def rectangle(boxes, w, h):
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
    pad_x, pad_y = .2 * (x1 - x0), .2 * (y1 - y0)
    x0, x1, y0, y1 = x0 - pad_x, x1 + pad_x, y0 - pad_y, y1 + pad_y
    min_w, min_h = w / 8, h / 8
    if x1 - x0 < min_w:
        c = (x0 + x1) / 2
        x0, x1 = c - min_w / 2, c + min_w / 2
    if y1 - y0 < min_h:
        c = (y0 + y1) / 2
        y0, y1 = c - min_h / 2, c + min_h / 2
    return max(0, int(x0)), max(0, int(y0)), min(w, int(x1 + 1)), min(h, int(y1 + 1))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def main(names):
    inputs = {r['sample_id']: r for r in read_jsonl(DATA/'inputs.jsonl')}
    refs = {r['sample_id']: r['answer'] for r in read_jsonl(DATA/'references.jsonl')}
    (DATA/'crops').mkdir(exist_ok=True)
    index = {r['sample_id']: r for r in read_jsonl(DATA/'crops'/'index.jsonl')} if (DATA/'crops'/'index.jsonl').exists() else {}
    for name in names:
        ids = []
        for sid in read_json(DATA/'manifests'/(name + '.json'))['sample_ids']:
            rec = inputs[sid]
            img_path = PROJECT/rec['image_path']
            det = Path(img_path).parent/'detection.json'
            dets = read_json(det) if det.exists() else []
            labels, rule = targets(rec['question'], dets, refs[sid])
            if not labels or rule == 'answer_organ':
                continue
            img = Image.open(img_path).convert('RGB')
            w, h = img.size
            t = rectangle(boxes_for(labels, dets), w, h)
            p = (w - t[2], h - t[3], w - t[0], h - t[1])
            img.crop(t).save(DATA/'crops'/f'{sid}_target.png')
            img.crop(p).save(DATA/'crops'/f'{sid}_placebo.png')
            index[sid] = {'sample_id': sid, 'rule': rule, 'labels': labels, 'target_rect': t, 'placebo_rect': p,
                          'iou_target_placebo': round(iou(t, p), 3)}
            ids.append(sid)
        write_json(DATA/'manifests'/(name + '_guided.json'),
                   {'name': name + '_guided', 'parent': name, 'n': len(ids), 'sample_ids': ids,
                    'sampling': 'questions with a non-leaking SLAKE target region (make_crops.py)'})
        print(name, len(ids))
    write_jsonl(DATA/'crops'/'index.jsonl', list(index.values()))


if __name__ == '__main__':
    main(sys.argv[1:])
