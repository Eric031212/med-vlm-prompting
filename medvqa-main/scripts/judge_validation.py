"""Human validation of the judge on a stratified sample of judged items; no API calls.

Sampling: unique judged triples from judge/runs/<pattern>/scored.jsonl, with a fixed quota per
judge label, and round-robin over (model, dataset) inside each label so every model and dataset
appears. The reviewer sees question, reference and candidate, picks a label, and only then sees
the judge's label. Because the sample is label-stratified, agreement is also reported reweighted
to the label prevalence of the whole judged pool.

  python scripts/judge_validation.py build --pattern '*-test-v3c'
  python scripts/judge_validation.py score            # reads judge/validation/judge_validation.jsonl
"""
import argparse
import collections
import fnmatch
import json
import random

from common import digest, read_json, read_jsonl, write_json
from judge import DEFAULT_SOURCE, JUDGE_DIR, load_data
from score import strict_norm

LABELS = ['equivalent', 'partially_equivalent', 'not_equivalent']
QUOTA = {'equivalent': 32, 'partially_equivalent': 24, 'not_equivalent': 24}
OUT = JUDGE_DIR/'validation'


def questions(source=DEFAULT_SOURCE):
    out = {}
    for ds in ['vqarad', 'slake', 'pathvqa']:
        out.update({k: v['question'] for k, v in load_data(source, ds)[0].items()})
    return out


def pool(pattern, question_of):
    """Unique judged triples (question, reference, candidate) with the (model, dataset) strata they occur in."""
    items = {}
    for d in sorted((JUDGE_DIR/'runs').iterdir()):
        if not fnmatch.fnmatch(d.name, pattern) or not (d/'summary.json').exists():
            continue
        meta = read_json(d/'summary.json')
        if meta['run_id'] != d.name:  # subset summaries (e.g. _test_untouched) repeat the full run's items
            continue
        model, dataset = meta['run_id'].split('-')[0], meta['run_id'].split('-')[-3]
        for r in read_jsonl(d/'scored.jsonl'):
            if r['route'] != 'judge' or not r['judge_label']:
                continue
            q = question_of[r['sample_id']]
            key = digest([' '.join(q.split()), strict_norm(r['reference']), strict_norm(r['answer'])])
            items.setdefault(key, {'item_id': key[:16], 'sample_id': r['sample_id'], 'question': q,
                                   'answer': r['answer'], 'reference': r['reference'], 'label': r['judge_label'],
                                   'strata': set()})
            items[key]['strata'].add((model, dataset))
    return items


def sample(items, quota=QUOTA, seed=42):
    rng = random.Random(seed)
    picked = []
    for label, n in quota.items():
        by = collections.defaultdict(list)
        for k in sorted(items):
            if items[k]['label'] == label:
                by[min(items[k]['strata'])].append(items[k])
        for v in by.values():
            rng.shuffle(v)
        strata, chosen = sorted(by), []
        while len(chosen) < n and any(by.values()):
            for s in strata:
                if by[s] and len(chosen) < n:
                    chosen.append(by[s].pop())
        picked += chosen
    rng.shuffle(picked)
    return picked


def cohen_kappa(pairs, labels):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ha, jb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    pe = sum(ha[l] * jb[l] for l in labels) / n / n
    return None if pe == 1 else (po - pe) / (1 - pe)


def score():
    sample_rows = {r['item_id']: r for r in read_json(OUT/'sample.json')['items']}
    human = read_jsonl(OUT/'judge_validation.jsonl')
    pairs = [(h['human_label'], sample_rows[h['item_id']]['label']) for h in human]
    binary = [(a == 'equivalent', b == 'equivalent') for a, b in pairs]
    prevalence = read_json(OUT/'sample.json')['pool_label_counts']
    total = sum(prevalence.values())
    by_label = {l: [a == b for (a, b), (_, jl) in zip(binary, pairs) if jl == l] for l in LABELS}
    reweighted = sum(prevalence.get(l, 0) / total * (sum(v) / len(v)) for l, v in by_label.items() if v)
    result = {'n': len(pairs), 'reviewer': sorted({h['reviewer'] for h in human}),
              'three_way_agreement': sum(a == b for a, b in pairs) / len(pairs),
              'three_way_kappa': cohen_kappa(pairs, LABELS),
              'binary_equivalent_agreement': sum(a == b for a, b in binary) / len(binary),
              'binary_kappa': cohen_kappa(binary, [True, False]),
              'binary_agreement_reweighted_to_pool': reweighted,
              'binary_agreement_by_judge_label': {l: sum(v) / len(v) if v else None for l, v in by_label.items()},
              'confusion_human_vs_judge': {f'{a}|{b}': n for (a, b), n in collections.Counter(pairs).items()}}
    write_json(OUT/'validation_summary.json', result)
    print(json.dumps(result, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--pattern', required=True)
    sub.add_parser('score')
    args = ap.parse_args()
    if args.cmd == 'score':
        score()
        return
    items = pool(args.pattern, questions())
    chosen = sample(items)
    rows = [{'item_id': i['item_id'], 'sample_id': i['sample_id'], 'question': i['question'],
             'reference': i['reference'], 'candidate': i['answer'], 'label': i['label'],
             'strata': sorted(map(list, i['strata']))} for i in chosen]
    write_json(OUT/'sample.json', {'pattern': args.pattern, 'quota': QUOTA, 'items': rows,
                                   'pool_label_counts': dict(collections.Counter(i['label'] for i in items.values()))})
    page = [{k: r[k] for k in ['item_id', 'question', 'reference', 'candidate', 'label']} | {'reason': ''} for r in rows]
    data = json.dumps(page, ensure_ascii=False).replace('</', '<\\/')
    (OUT/'validation.html').write_text(TEMPLATE.replace('__DATA__', data))
    print('Wrote', OUT/'validation.html', 'with', len(rows), 'items')


TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Judge Validation</title>
<style>
:root{--bg:#fafaf9;--card:#fff;--ink:#1c1917;--muted:#57534e;--line:#e7e5e4;--accent:#1d4ed8;--ok:#15803d;--bad:#b91c1c}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--card:#292524;--ink:#f5f5f4;--muted:#a8a29e;--line:#44403c;--accent:#93c5fd;--ok:#86efac;--bad:#fca5a5}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,sans-serif}
header{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--line);padding:12px 16px;display:flex;flex-wrap:wrap;gap:10px;align-items:center}
h1{font-size:17px;margin:0 10px 0 0}input[type=text]{padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
button{padding:7px 12px;border-radius:6px;border:1px solid var(--accent);background:var(--accent);color:var(--card);font-weight:600;cursor:pointer}
main{max-width:860px;margin:0 auto;padding:16px}.note{color:var(--muted)}
.item{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:0 0 14px}
.item dt{color:var(--muted);font-size:13px}.item dd{margin:0 0 8px}.choices label{margin-right:14px}
.reveal{font-size:13px;color:var(--muted);margin-top:8px}.agree{color:var(--ok)}.disagree{color:var(--bad)}
</style></head><body>
<header><h1>Judge validation</h1><input type="text" id="reviewer" placeholder="Your name"><span id="progress"></span><button id="export">Export judge_validation.jsonl</button></header>
<main><p class="note">No medical knowledge needed. Treat the reference as correct and decide only whether the candidate <b>says the same thing</b>.
<b>equivalent</b>: same meaning (synonym, abbreviation, extra non-conflicting detail). <b>partially_equivalent</b>: overlaps but missing a part, broader/narrower, or adds a meaning-changing claim. <b>not_equivalent</b>: different or contradictory answer, or a hedge between alternatives.
The judge's label appears only after you choose.</p><div id="items"></div></main>
<script>
const ITEMS = __DATA__, LABELS = ['equivalent','partially_equivalent','not_equivalent'], KEY = 'judge-validation-v3';
let state = {}; try { state = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} progress(); };
const esc = t => { const d = document.createElement('div'); d.textContent = t; return d.innerHTML; };
function progress(){ document.getElementById('progress').textContent = Object.keys(state).length + '/' + ITEMS.length + ' labelled'; }
const root = document.getElementById('items');
ITEMS.forEach((it, i) => {
  const el = document.createElement('section'); el.className = 'item';
  el.innerHTML = `<dl><dt>${i+1}. Question</dt><dd>${esc(it.question)}</dd><dt>Reference</dt><dd><b>${esc(it.reference)}</b></dd><dt>Candidate</dt><dd><b>${esc(it.candidate)}</b></dd></dl>
  <div class="choices">${LABELS.map(l => `<label><input type="radio" name="r${i}" value="${l}" ${state[it.item_id]===l?'checked':''}> ${l}</label>`).join('')}</div><div class="reveal"></div>`;
  const reveal = () => { const h = state[it.item_id]; if (!h) return; const r = el.querySelector('.reveal');
    r.innerHTML = `Judge: <span class="${h===it.label?'agree':'disagree'}">${esc(it.label)}</span> — ${esc(it.reason)}`; };
  el.addEventListener('change', e => { state[it.item_id] = e.target.value; save(); reveal(); });
  reveal(); root.appendChild(el);
});
try { document.getElementById('reviewer').value = localStorage.getItem(KEY+'-who') || ''; } catch (e) {}
document.getElementById('reviewer').oninput = e => { try { localStorage.setItem(KEY+'-who', e.target.value); } catch (x) {} };
document.getElementById('export').onclick = () => {
  const who = document.getElementById('reviewer').value.trim();
  if (!who) { alert('Enter your name first.'); return; }
  if (Object.keys(state).length < ITEMS.length && !confirm('Not all items are labelled. Export anyway?')) return;
  const rows = ITEMS.filter(it => state[it.item_id]).map(it => JSON.stringify({item_id: it.item_id, human_label: state[it.item_id], reviewer: who, reviewed_at: new Date().toISOString()}));
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([rows.join('\n') + '\n'], {type: 'application/jsonl'}));
  a.download = 'judge_validation.jsonl'; a.click();
};
progress();
</script></body></html>'''

if __name__ == '__main__':
    main()
