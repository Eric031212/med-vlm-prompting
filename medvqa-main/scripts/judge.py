"""Text-only LLM judge of answer equivalence for runs (semantic, "lenient" accuracy).

Reads run folders read-only (runs are never written to) and writes everything under
judge/ (inside medvqa-main/). Per prediction record:
  - not completed, empty or "uncertain"          -> wrong (never judged)
  - strict match (score.strict_norm)              -> correct (never judged)
  - reference is yes/no                           -> rule-based leading yes/no match (never judged)
  - otherwise                                     -> judged; correct iff label == 'equivalent'
The judge sees only the question, the reference and the candidate (case-folded), never the
image, model, strategy, dataset or sample ID. Identical triples are judged once (content-hash
cache shared by all runs). The instructions are fixed on dev and frozen (`freeze`) before any
test item is judged; the test gate refuses a changed protocol.

  python scripts/judge.py plan --pattern '*-test-v3c'                  # counts and cost, no calls
  python scripts/judge.py judge --split dev --pattern '*-dev-v3c' --execute
  python scripts/judge.py freeze --note '...'                             # after inspecting dev
  python scripts/judge.py judge --split test --pattern '*-test-v3c' --execute
  python scripts/judge.py summarize --pattern '*-test-v3c' --subset vqarad=test_untouched
"""
import argparse
import collections
import concurrent.futures
import fcntl
import fnmatch
import json
import threading
import time
from pathlib import Path

import yaml

from common import PROJECT, ROOT, append_jsonl, digest, now, read_json, read_jsonl, write_json, write_jsonl
from score import UNCERTAIN, strict_norm, yes_no

CONFIG = 'configs/judge.yaml'
JUDGE_DIR = ROOT/'judge'
LEDGER = JUDGE_DIR/'gemini_judge_ledger.jsonl'
FROZEN = JUDGE_DIR/'FROZEN.json'
DEFAULT_SOURCE = ROOT
LABELS = ['equivalent', 'partially_equivalent', 'not_equivalent']
INSTRUCTIONS = """You compare a candidate answer with a reference answer for a medical visual question.
You cannot see the image. Do not judge whether the reference is medically correct; treat it as ground truth.
Decide whether the candidate states the same answer as the reference:
- equivalent: same meaning. Count as equivalent: synonyms; singular vs plural ("lung" / "lungs"); abbreviation vs full form ("CT" / "computed tomography"); spelling variants; word order; the same items of a list in a different order; added words that only restate the reference or add non-conflicting location or plane detail ("liver" / "the liver, in the upper right abdomen").
- partially_equivalent: overlaps but is not the same answer: broader or narrower than the reference ("abdomen" / "liver"), missing part of a multi-part reference, or containing the reference plus an extra claim that changes the meaning.
- not_equivalent: a different answer, a different side or direction (left / right, upper / lower), a contradiction, or a hedge that lists several alternatives.
Return JSON only: {"label": "<equivalent|partially_equivalent|not_equivalent>", "reason": "<at most 25 words>"}"""


def load_config(root=ROOT):
    cfg = yaml.safe_load((root/CONFIG).read_text())
    if cfg['provider'] != 'gemini' or cfg['base_url'] != 'https://generativelanguage.googleapis.com':
        raise ValueError('Judge uses the official Gemini Developer API only')
    if not 0 < cfg['budget_usd'] <= 10 or not 0 < cfg['max_calls'] <= 50000 or not 0 <= cfg['max_retries'] <= 3:
        raise ValueError('Judge limits exceed the authorized profile ($10 cap)')
    if not 1 <= cfg['workers'] <= 16:
        raise ValueError('workers must be between 1 and 16')
    return cfg


def protocol(cfg):
    """Everything that changes a judgement; the test gate compares its digest with FROZEN.json."""
    return {'instructions': INSTRUCTIONS, 'model': cfg['model'], 'thinking_level': cfg['thinking_level'],
            'max_output_tokens': cfg['max_output_tokens'], 'labels': LABELS}


def source_runs(source, pattern):
    runs = []
    for d in sorted((source/'runs').iterdir()):
        if fnmatch.fnmatch(d.name, pattern) and (d/'freeze.json').exists() and (d/'predictions.jsonl').exists():
            runs.append(d)
    return runs


def run_split(run_dir):
    """'test' for any manifest derived from a test split (test, test_untouched, test_position, ...)."""
    return 'test' if read_json(run_dir/'freeze.json')['manifest_name'].startswith('test') else 'dev'


def load_data(source, dataset):
    data = source/'data'/dataset
    return ({r['sample_id']: r for r in read_jsonl(data/'inputs.jsonl')},
            {r['sample_id']: r['answer'] for r in read_jsonl(data/'references.jsonl')})


def classify(pred, question, gold):
    """Return (route, item). route in strict | yes_no_right | yes_no_wrong | failed | judge."""
    answer = pred.get('answer')
    a, g = strict_norm(answer), strict_norm(gold)
    if pred['status'] != 'completed' or not a or a in UNCERTAIN:
        return 'failed', None
    if a == g:
        return 'strict', None
    if g in ('yes', 'no'):
        return ('yes_no_right' if yes_no(answer) == g else 'yes_no_wrong'), None
    return 'judge', {'question': ' '.join(question.split()), 'reference': g, 'candidate': a}


def run_records(run_dir, source, subset_ids=None):
    freeze = read_json(run_dir/'freeze.json')
    inputs, refs = load_data(source, freeze['dataset'])
    out = []
    for p in read_jsonl(run_dir/'predictions.jsonl'):
        if subset_ids is not None and p['sample_id'] not in subset_ids:
            continue
        rec = inputs[p['sample_id']]
        route, item = classify(p, rec['question'], refs[p['sample_id']])
        out.append({'sample_id': p['sample_id'], 'strategy': p['strategy'], 'image_id': rec['image_id'],
                    'answer_type': rec['answer_type'], 'answer': p.get('answer'),
                    'reference': refs[p['sample_id']], 'route': route, 'item': item})
    return out


def build_request(item, cfg):
    payload = json.dumps({'question': item['question'], 'reference_answer': item['reference'],
                          'candidate_answer': item['candidate']}, ensure_ascii=False)
    return {'model': cfg['model'], 'contents': [{'role': 'user', 'parts': [{'text': payload}]}],
            'config': {'system_instruction': INSTRUCTIONS, 'max_output_tokens': cfg['max_output_tokens'],
                       'response_mime_type': 'application/json',
                       'thinking_config': {'thinking_level': cfg['thinking_level'], 'include_thoughts': False},
                       'automatic_function_calling': {'disable': True}}}


def cache_path(key):
    return JUDGE_DIR/'cache'/key[:2]/(key + '.json')


def parse_judgement(text):
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None, 'unparseable'
    if not isinstance(data, dict) or data.get('label') not in LABELS:
        return None, 'invalid_label'
    return data['label'], str(data.get('reason', ''))[:300]


class Ledger:
    """Append-only JSONL ledger with a hard budget; reservations count at their upper bound until settled."""

    def __init__(self, path, cfg):
        self.path, self.cfg, self.lock = Path(path), cfg, threading.Lock()
        self.charged, self.calls = {}, 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            for e in read_jsonl(self.path):
                self.charged[e['attempt']] = e['usd']
                self.calls = max(self.calls, e['attempt'] + 1)
        self.last_start = 0.0

    @property
    def spent(self):
        return sum(self.charged.values())

    def bound(self, request):
        p = self.cfg['pricing']
        text = len(request['config']['system_instruction'].encode()) + len(request['contents'][0]['parts'][0]['text'].encode())
        return ((text + 512) * p['input_per_million'] + request['config']['max_output_tokens'] * p['output_per_million']) / 1e6

    def reserve(self, key, request):
        with self.lock:
            bound = self.bound(request)
            if self.calls >= self.cfg['max_calls'] or self.spent + bound > self.cfg['budget_usd']:
                return None
            wait = self.last_start + self.cfg['min_interval_seconds'] - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.last_start = time.monotonic()
            index, self.calls = self.calls, self.calls + 1
            self.charged[index] = bound
            append_jsonl(self.path, {'attempt': index, 'key': key, 'event': 'reserved', 'usd': bound, 'time': now()})
            return index

    def settle(self, index, usage):
        p = self.cfg['pricing']
        cost = (usage['input_tokens'] * p['input_per_million'] + usage['output_tokens'] * p['output_per_million']) / 1e6
        with self.lock:
            self.charged[index] = cost
            append_jsonl(self.path, {'attempt': index, 'event': 'settled', 'usd': cost, 'time': now()})
        return cost


def judge_item(item, cfg, client, ledger, generate, parse_response):
    request = build_request(item, cfg)
    key = digest(request)
    path = cache_path(key)
    if path.exists():
        cached = read_json(path)
        if cached.get('status') == 'judged':
            return cached
        # An invalid judge output is retried; the old file is kept beside the new one for the record.
        path.rename(path.with_name(path.stem + '.invalid-' + ''.join(c for c in now() if c.isdigit()) + '.json'))
    errors = []
    for attempt in range(cfg['max_retries'] + 1):
        index = ledger.reserve(key, request)
        if index is None:
            return {'status': 'budget_exhausted'}
        try:
            response = generate(client, request)
        except Exception as e:  # provider errors are recorded without credentials
            from gemini_provider import safe_error_details
            code = getattr(e, 'code', None) or getattr(e, 'status_code', None)
            errors.append({'type': type(e).__name__, 'http_status': code, **safe_error_details(e)})
            if code in [400, 401, 403, 404]:
                raise SystemExit('Judge configuration error HTTP ' + str(code) + ': ' + errors[-1]['provider_message'])
            time.sleep(min(2 ** attempt, 8))
            continue
        parsed = parse_response(response)
        label, reason = parse_judgement(parsed['raw_output']) if parsed['status'] == 'completed' else (None, parsed['status'])
        result = {'status': 'judged' if label else 'judge_output_invalid', 'label': label, 'reason': reason,
                  'item': item, 'raw_output': parsed['raw_output'], 'response_model': parsed['response_model'],
                  'usage': parsed['usage'], 'cost_usd': ledger.settle(index, parsed['usage']) if parsed['usage'] else None,
                  'errors': errors, 'time': now()}
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, result)
        return result
    return {'status': 'api_failure', 'errors': errors}


def collect_items(runs, source):
    items = {}
    for run in runs:
        for r in run_records(run, source):
            if r['route'] == 'judge':
                items.setdefault(digest([r['item'][k] for k in ['question', 'reference', 'candidate']]), r['item'])
    return [items[k] for k in sorted(items)]  # sorted by content hash: deterministic, unrelated to run order


def lookup(item, cfg):
    path = cache_path(digest(build_request(item, cfg)))
    return read_json(path) if path.exists() else None


def summarize_run(run_dir, source, cfg, subset=None):
    freeze = read_json(run_dir/'freeze.json')
    ids = None
    if subset:
        ids = set(read_json(source/'data'/freeze['dataset']/'manifests'/(subset + '.json'))['sample_ids'])
    rows = []
    for r in run_records(run_dir, source, ids):
        label = None
        if r['route'] == 'judge':
            j = lookup(r['item'], cfg)
            label = j['label'] if j and j.get('status') == 'judged' else None
        lenient = {'strict': True, 'yes_no_right': True, 'yes_no_wrong': False, 'failed': False}.get(r['route'])
        if r['route'] == 'judge':
            lenient = None if label is None else label == 'equivalent'
        rows.append({k: r[k] for k in ['sample_id', 'strategy', 'image_id', 'answer_type', 'answer', 'reference', 'route']}
                    | {'judge_label': label, 'strict': r['route'] == 'strict', 'lenient': lenient})
    by = {}
    for s in sorted({r['strategy'] for r in rows}):
        sub = [r for r in rows if r['strategy'] == s]
        routes = collections.Counter(r['route'] for r in sub)
        labels = collections.Counter(r['judge_label'] for r in sub if r['route'] == 'judge')
        pending = sum(r['lenient'] is None for r in sub)
        by[s] = {'n': len(sub), 'strict': sum(r['strict'] for r in sub) / len(sub),
                 'lenient': None if pending else sum(r['lenient'] for r in sub) / len(sub),
                 'lenient_by_answer_type': {t: None if pending else
                                            sum(r['lenient'] for r in sub if r['answer_type'] == t) /
                                            max(1, sum(r['answer_type'] == t for r in sub))
                                            for t in sorted({r['answer_type'] for r in sub})},
                 'routes': dict(routes), 'judge_labels': {str(k): v for k, v in labels.items()}, 'pending': pending}
    name = run_dir.name + ('_' + subset if subset else '')
    out = JUDGE_DIR/'runs'/name
    write_jsonl(out/'scored.jsonl', rows)
    write_json(out/'summary.json', {'run_id': run_dir.name, 'source': str(run_dir.relative_to(PROJECT)) if run_dir.is_relative_to(PROJECT) else str(run_dir),
                                    'subset': subset or freeze['manifest_name'], 'judge_model': cfg['model'],
                                    'protocol_sha256': digest(protocol(cfg)), 'frozen': frozen_ok(cfg),
                                    'generated_at': now(), 'strategies': by})
    return by


def frozen_ok(cfg):
    return FROZEN.exists() and read_json(FROZEN)['protocol_sha256'] == digest(protocol(cfg))


def estimate_cost(items, cfg, per_call_usd=0.000166):
    """Point estimate from the pilot judge's realised mean cost per call; the hard cap uses upper bounds."""
    return round(len(items) * per_call_usd, 2)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ['plan', 'judge', 'summarize']:
        p = sub.add_parser(name)
        p.add_argument('--pattern', required=True, help="Run-folder glob, e.g. '*-test-v3c'")
        p.add_argument('--source', default=str(DEFAULT_SOURCE), help='Experiment folder holding runs/ and data/')
        if name == 'judge':
            p.add_argument('--split', choices=['dev', 'test'], required=True)
            p.add_argument('--execute', action='store_true', help='Make paid API calls; otherwise dry run')
            p.add_argument('--limit', type=int, help='Judge only the first N unique items (smoke)')
        if name == 'summarize':
            p.add_argument('--subset', action='append', default=[], help='dataset=manifest, e.g. vqarad=test_untouched')
    f = sub.add_parser('freeze')
    f.add_argument('--note', required=True)
    f.add_argument('--signed-by', default='AI-assisted review (not a human inspection)')
    args = ap.parse_args()
    cfg = load_config()

    if args.cmd == 'freeze':
        dev = [j for j in (JUDGE_DIR/'cache').rglob('*.json')] if (JUDGE_DIR/'cache').exists() else []
        if not dev:
            raise SystemExit('No judged dev items yet; judge dev before freezing.')
        if FROZEN.exists() and not frozen_ok(cfg):
            raise SystemExit('FROZEN.json exists with a different protocol; a new protocol needs a new judge folder.')
        write_json(FROZEN, {'protocol_sha256': digest(protocol(cfg)), 'protocol': protocol(cfg),
                            'note': args.note, 'signed_by': args.signed_by, 'time': now()})
        print('Frozen judge protocol', digest(protocol(cfg))[:12])
        return

    source = Path(args.source).resolve()
    runs = source_runs(source, args.pattern)
    if not runs:
        raise SystemExit('No runs match ' + args.pattern)

    if args.cmd == 'summarize':
        subsets = dict(s.split('=', 1) for s in args.subset)
        for run in runs:
            ds = read_json(run/'freeze.json')['dataset']
            for subset in [None] + ([subsets[ds]] if ds in subsets and run_split(run) == 'test' else []):
                by = summarize_run(run, source, cfg, subset)
                for s, m in by.items():
                    len_txt = 'pending %d' % m['pending'] if m['lenient'] is None else '%.3f' % m['lenient']
                    print(f"{run.name}{'/' + subset if subset else ''} {s}: strict {m['strict']:.3f} lenient {len_txt}")
        return

    splits = {run.name: run_split(run) for run in runs}
    if args.cmd == 'judge':
        wrong = [n for n, s in splits.items() if s != args.split]
        if wrong:
            raise SystemExit(f'Runs not in split {args.split}: {wrong}')
        if args.split == 'test' and not frozen_ok(cfg):
            raise SystemExit('Test judging needs a protocol frozen on dev (judge.py freeze); none matches.')
    items = collect_items(runs, source)
    todo = [i for i in items if (lookup(i, cfg) or {}).get('status') != 'judged']
    print(f'{len(runs)} runs, {len(items)} unique items to judge, {len(todo)} not cached; '
          f'estimated ${estimate_cost(todo, cfg)} (cap ${cfg["budget_usd"]})')
    if args.cmd == 'plan' or not args.execute:
        print('Dry run: zero API calls made.')
        return
    if args.limit:
        todo = todo[:args.limit]
    import gemini_provider as gemini
    key = gemini.resolve_key()
    JUDGE_DIR.mkdir(exist_ok=True)
    with (JUDGE_DIR/'judge.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another judge process is active; no calls made.')
        ledger = Ledger(LEDGER, cfg)
        print(f'Ledger so far: {ledger.calls} calls, ${ledger.spent:.4f}')
        with gemini.make_client(cfg, key) as client:
            client.models.get(model=cfg['model'])
            status = collections.Counter()
            with concurrent.futures.ThreadPoolExecutor(cfg['workers']) as pool:
                futures = [pool.submit(judge_item, i, cfg, client, ledger, gemini.generate, gemini.parse_response) for i in todo]
                for n, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                    if fut.cancelled():  # cancelled after the budget ran out; those items stay uncached
                        status['cancelled'] += 1
                        continue
                    r = fut.result()
                    status[r.get('label') or r['status']] += 1
                    if n % 200 == 0 or n == len(futures):
                        print(n, dict(status), f'${ledger.spent:.4f}', flush=True)
                    if r['status'] == 'budget_exhausted':
                        for other in futures:
                            other.cancel()
    print('Done:', dict(status), f'ledger total ${ledger.spent:.4f}')


if __name__ == '__main__':
    main()
