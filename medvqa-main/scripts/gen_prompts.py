"""P: generate 10 paraphrases of the B1 (closed, open) and B2 instructions with a larger LLM, once, then freeze.

The meta-prompt contains only the task description, the branch's purpose, its current instruction and
the output-format constraints: no dataset questions, answers or image findings. Outputs that break a
constraint are rejected (the whole branch fails; nothing is repaired). Files are written to
prompts/P/ and never overwritten; prompts/P/GENERATION.json records the meta-prompts, model and raw output.

  python scripts/gen_prompts.py             # dry run: prints the meta-prompts
  python scripts/gen_prompts.py --execute   # one API call per branch (needs GEMINI_API_KEY)
"""
import argparse
import json
import re

from common import ROOT, digest, now, write_json
from judge import Ledger
from strategies import N_PARAPHRASES, PROMPT_DIR

OUT = PROMPT_DIR/'P'
CFG = {'provider': 'gemini', 'base_url': 'https://generativelanguage.googleapis.com', 'model': 'gemini-3.8-flash',
       'thinking_level': 'low', 'max_output_tokens': 8192, 'timeout_seconds': 120, 'max_retries': 0,
       'min_interval_seconds': 1, 'budget_usd': 0.5, 'max_calls': 10,
       # Upper-bound pricing for the ledger reservation; settle() uses the reported token counts.
       'pricing': {'input_per_million': 0.5, 'output_per_million': 3.0}}
BRANCHES = {
    'B1_closed': {'source': 'S1_closed.txt',
                  'purpose': 'Answer-format constraint for yes/no questions. The model sees a medical image and a '
                             'question and must reply with exactly one word, "yes" or "no", and nothing else.',
                  'constraints': 'Each instruction must require a one-word reply that is exactly "yes" or "no".'},
    'B1_open': {'source': 'S1_open.txt',
                'purpose': 'Answer-format constraint for open questions. The model sees a medical image and a '
                           'question and must reply with the shortest possible answer, usually one or two words '
                           '(for example just the organ, the side, the modality abbreviation, the plane, or a '
                           'number written as digits), with no qualifying words, no explanation, no full sentence '
                           'and no final period.',
                'constraints': 'Each instruction must ask for the shortest possible answer of usually one or two '
                               'words, with no explanation.'},
    'B2': {'source': 'S2_cot.txt',
           'purpose': 'Chain of thought. The model sees a medical image and a question, first reasons step by step '
                      'about what the image shows, and then writes a final line of the form "Answer: <answer>".',
           'constraints': 'Each instruction must ask for step-by-step reasoning first and then a final line that '
                          'starts with "Answer:". Each must contain the literal placeholder {answer_format} exactly '
                          'once, in the sentence about the final line; it is later replaced by a format rule. Say '
                          'that format rules apply only to the final line, never to the reasoning.'},
}
META = """You write instruction prompts for a research study on how prompt wording affects vision-language models that answer medical visual questions. The study is a public-dataset benchmark; no patient care is involved.

Purpose of this branch: {purpose}

Current instruction:
<<<{current}>>>

Write {n} alternative instructions with the same purpose and the same required output format. Vary the wording, the length (between 20 and 90 words), the tone and the structure (for example plain sentences, a short numbered list, or a role statement). Requirements:
- {constraints}
- Do not include example questions, example answers, image findings or medical facts.
- Do not use curly braces except where a placeholder is required.
Return JSON only: {{"prompts": ["...", "..."]}} with exactly {n} distinct strings."""


def meta_prompt(branch):
    b = BRANCHES[branch]
    return META.format(purpose=b['purpose'], current=(PROMPT_DIR/b['source']).read_text().strip(),
                       constraints=b['constraints'], n=N_PARAPHRASES)


def validate(branch, prompts):
    """Return a list of problems (empty = valid)."""
    problems = []
    if not isinstance(prompts, list) or len(prompts) != N_PARAPHRASES:
        return ['expected a list of %d prompts' % N_PARAPHRASES]
    if len({' '.join(p.casefold().split()) for p in prompts}) != len(prompts):
        problems.append('duplicate prompts')
    for k, p in enumerate(prompts):
        if not isinstance(p, str) or not p.strip():
            problems.append(f'{k}: empty')
            continue
        words = len(p.split())
        if not 12 <= words <= 120:
            problems.append(f'{k}: {words} words')
        braces = re.findall(r'\{[^{}]*\}', p)
        if branch == 'B2':
            if braces != ['{answer_format}']:
                problems.append(f'{k}: needs exactly one {{answer_format}} and no other braces')
            if 'answer:' not in p.casefold():
                problems.append(f'{k}: no "Answer:" final-line format')
        elif braces or '{' in p or '}' in p:
            problems.append(f'{k}: unexpected braces')
        if branch == 'B1_closed' and not (re.search(r'\byes\b', p, re.I) and re.search(r'\bno\b', p, re.I)):
            problems.append(f'{k}: must require yes or no')
    return problems


def file_name(branch, k):
    return f'P_{branch}_{k}.txt'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true')
    args = ap.parse_args()
    if not args.execute:
        for b in BRANCHES:
            print('=====', b, '\n' + meta_prompt(b))
        print('Dry run: zero API calls made.')
        return
    if OUT.exists() and any(OUT.glob('*.txt')):
        raise SystemExit('prompts/P/ already exists; paraphrases are generated once and frozen.')
    import gemini_provider as gemini
    key = gemini.resolve_key()
    ledger = Ledger(ROOT/'runs/gemini_promptgen_ledger.jsonl', CFG)
    record = {'model': CFG['model'], 'time': now(), 'branches': {}}
    results = {}
    with gemini.make_client(CFG, key) as client:
        for b in BRANCHES:
            request = {'model': CFG['model'], 'contents': [{'role': 'user', 'parts': [{'text': meta_prompt(b)}]}],
                       'config': {'system_instruction': 'Follow the instructions exactly.', 'response_mime_type': 'application/json',
                                  'max_output_tokens': CFG['max_output_tokens'],
                                  'thinking_config': {'thinking_level': CFG['thinking_level'], 'include_thoughts': False},
                                  'automatic_function_calling': {'disable': True}}}
            index = ledger.reserve(digest(request), request)
            if index is None:
                raise SystemExit('Prompt-generation budget exhausted')
            parsed = gemini.parse_response(gemini.generate(client, request))
            if parsed['usage']:
                ledger.settle(index, parsed['usage'])
            try:
                prompts = json.loads(parsed['raw_output'])['prompts']
            except (TypeError, ValueError, KeyError):
                prompts = None
            problems = validate(b, prompts) if prompts is not None else ['unparseable output']
            record['branches'][b] = {'meta_prompt': meta_prompt(b), 'raw_output': parsed['raw_output'],
                                     'response_model': parsed['response_model'], 'usage': parsed['usage'],
                                     'problems': problems}
            results[b] = prompts
    # Every attempt is kept for the record, including rejected ones.
    write_json(ROOT/'runs'/('promptgen_attempt_' + record['time'].replace(':', '') + '.json'), record)
    bad = {b: r['problems'] for b, r in record['branches'].items() if r['problems']}
    if bad:
        raise SystemExit('Rejected (nothing written to prompts/P/): ' + json.dumps(bad, indent=1))
    OUT.mkdir(parents=True)
    for b, prompts in results.items():
        for k, p in enumerate(prompts):
            (OUT/file_name(b, k)).write_text(p.strip() + '\n')
    write_json(OUT/'GENERATION.json', record)
    print('Wrote', sum(len(v) for v in results.values()), 'prompts to', OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
