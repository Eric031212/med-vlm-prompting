"""Prompting strategies: request construction and answer parsing.

Each strategy is a list of stages. A stage is one model call built from a frozen prompt
template; its parser turns the visible text into a final answer (or None = parse failure).
Requests use an explicit allowlist: the question text, the image, and earlier-stage output.
Dataset labels (answer_type, question_type) are never sent to the model or used for routing;
the closed/open decision comes from `infer_answer_type`, a rule on the question text alone.
"""
import collections
import json
import re

from common import PROJECT, ROOT, normalize, sha

PROMPT_DIR = ROOT/'prompts'
STRATEGIES = ['S0', 'S1', 'S2', 'S3', 'S4', 'C0', 'R0', 'R0s', 'S1F']
STAGES = {'S0': ['S0'], 'S1': ['S1'], 'S2': ['S2'], 'S3': ['S3_observe', 'S3_answer'], 'S4': ['S4'], 'C0': ['C0'],
          'R0': ['R0'], 'R0s': ['R0s'], 'S1F': ['S1F']}
IMAGE_STAGES = {'S0', 'S1', 'S2', 'S3_observe', 'S3_answer', 'S4', 'R0', 'R0s', 'S1F'}
# S1F = S1 with the image mirrored left-right (flip test on position questions).
HARNESSES = ['v6', 'native']
# 2026-10-24: B0/B1/B2 = S0/S1/S2, C0 unchanged. New:
#   B5    no image; JSON {"look_for", "answer"}: question understanding plus a format-constrained no-image answer.
#   D     describer stage (no image): a larger model writes a short guide to the question; run on the describer model.
#   B3    image + question + D's guide (read from the describer's run), B1 answer format.
#   P1.k  B1 with LLM-written paraphrase k of the instructions (prompts/P/P_B1_{closed,open}_k.txt), k = 0..9.
#   P2.k  B2 with paraphrase k (prompts/P/P_B2_k.txt, keeps {answer_format} and the "Answer:" final line).
#   B3s   self-description (design revision 10-25): the tested model writes its own guide from image + question (what is asked,
#         what to look for, which part of the image), then answers with image + question + guide (B1 format).
#         Supersedes D -> B3 (external describer, question only), which stays available for the record.
V2_STRATEGIES = list(STRATEGIES)
N_PARAPHRASES = 10
P_STAGES = [f'P1.{k}' for k in range(N_PARAPHRASES)] + [f'P2.{k}' for k in range(N_PARAPHRASES)]
V3_STRATEGIES = ['B5', 'D', 'B3'] + P_STAGES
STRATEGIES += V3_STRATEGIES + ['B3s']
STAGES.update({s: [s] for s in V3_STRATEGIES})
STAGES['B3s'] = ['B3s_guide', 'B3s_answer']
IMAGE_STAGES |= {'B3', 'B3s_guide', 'B3s_answer'} | set(P_STAGES)
# B3 minimal variant (dev only): one-phrase summary of the image, then the answer, in one call.
STRATEGIES += ['B3m']
STAGES['B3m'] = ['B3m']
IMAGE_STAGES |= {'B3m'}
# Attention guidance: full image + oracle crop of the target region; G_placebo is the rotated region (control).
G_STAGES = {'G_target': 'target', 'G_placebo': 'placebo'}
STRATEGIES += list(G_STAGES)
STAGES.update({s: [s] for s in G_STAGES})
IMAGE_STAGES |= set(G_STAGES)
# Abstention control (2026-11-16, pre-registered). 2x2 with S0/S1, one sentence changed:
#   B0n  S0 without 'If the evidence is insufficient, answer "uncertain".' (same parser and cap as S0)
#   B1u  S1_closed/S1_open with that sentence added before the last sentence, i.e. where S0 has it (same cap and
#        first-line stop as S1). Its parser keeps a bare "uncertain" as "uncertain" (scored wrong) instead of a
#        parse failure, so abstentions are counted; any other output is parsed exactly as S1.
ABSTAIN_STAGES = ['B0n', 'B1u']
STRATEGIES += ABSTAIN_STAGES
STAGES.update({s: [s] for s in ABSTAIN_STAGES})
IMAGE_STAGES |= set(ABSTAIN_STAGES)
# Missing control (2026-11-28, registered before any C0n output): the no-image prompt without the option.
#   C0n  C0 without 'If the evidence is insufficient, answer "uncertain".' No image; same parser, token cap and
#        truncation rule as C0. Estimates what can be answered from the question alone when declining is not invited.
STRATEGIES += ['C0n']
STAGES['C0n'] = ['C0n']
# Stages without their own max_new_tokens entry in the model configs use the cap of their analogue.
# B5 uses the 1024 cap of final-answer stages: in the GPU smoke (10-24) MedGemma opened a long thought segment
# without the image and hit 512 on 3/8 VQA-RAD dev items (the same reason an earlier dev round raised the answer caps).
TOKEN_KEY = {'B5': 'S1', 'D': 'S3_observe', 'B3': 'S1', 'B3s_guide': 'S3_observe', 'B3s_answer': 'S1',
             'G_target': 'S1', 'G_placebo': 'S1', 'B3m': 'S2', 'B0n': 'S0', 'B1u': 'S1', 'C0n': 'C0', **{s: 'S' + s[1] for s in P_STAGES}}
# Reproduction of the MedGemma report's zero-shot SLAKE prompt (Table A7): image, then the raw question,
# then the suffix; no system message (as the report did for MedGemma) or the "MI" system message (R0s,
# as the report did for other models). Added 2026-10-19 to explain the gap to the published numbers.
REPRO_STAGES = {'R0', 'R0s'}
# Format-constrained answer stages: only the first answer line is used (parse_short).
SHORT_STAGES = {'S1', 'S3_answer', 'S4', 'S1F', 'B3', 'B3s_answer', 'G_target', 'G_placebo', 'B1u'} | {s for s in P_STAGES if s.startswith('P1')}
YES_NO_CANDIDATES = ['yes', 'no', 'Yes', 'No']
THOUGHT_START, THOUGHT_END = '<unused94>', '<unused95>'
CLOSED_STARTS = {'is', 'are', 'was', 'were', 'does', 'do', 'did', 'can', 'could', 'has', 'have', 'had',
                 'will', 'would', 'should', 'shall', 'may', 'might', 'must'}


def load_prompts():
    """Top-level prompts plus the frozen paraphrases in prompts/P/ (if generated)."""
    files = sorted(PROMPT_DIR.glob('*.txt')) + sorted((PROMPT_DIR/'P').glob('*.txt'))
    return {p.stem: p.read_text().strip() for p in files}


def stage_prompt_keys(stage):
    """Prompt files a stage's request can use (any answer type)."""
    fmt = ['answer_format_closed', 'answer_format_open']
    if stage in ('S1', 'S4', 'S1F'):
        return ['S1_closed', 'S1_open']
    if stage in G_STAGES:
        return ['S1_closed', 'S1_open', 'G_prefix']
    if stage == 'B1u':
        return ['B1u_closed', 'B1u_open']
    if stage == 'S2':
        return ['S2_cot'] + fmt
    if stage in ('S3_answer', 'B5', 'B3m'):
        return [stage] + fmt
    if stage == 'B3':
        return ['B3_answer'] + fmt
    if stage == 'D':
        return ['D_describe']
    if stage == 'B3s_guide':
        return ['B3s_guide']
    if stage == 'B3s_answer':
        return ['B3s_answer'] + fmt
    if stage in ('R0', 'R0s'):
        return ['R0_slake_suffix', 'R0_system_medical']
    if stage.startswith('P1.'):
        return [f'P_B1_closed_{stage[3:]}', f'P_B1_open_{stage[3:]}']
    if stage.startswith('P2.'):
        return [f'P_B2_{stage[3:]}'] + fmt
    return [stage]  # S0, C0, S3_observe


def protocol_prompts(prompts, strategies):
    """Only the prompts the run's strategies use (protocol b, 10-25), so that editing one branch's prompt
    does not change the protocol, and so the dev -> test gate, of runs that never use it."""
    keys = sorted({k for s in strategies for stage in STAGES[s] for k in stage_prompt_keys(stage)})
    missing = [k for k in keys if k not in prompts]
    if missing:
        raise ValueError('Missing prompt files: ' + ', '.join(missing))
    return {k: prompts[k] for k in keys}


def max_tokens_for(stage, tokens):
    return tokens[stage] if stage in tokens else tokens[TOKEN_KEY[stage]]


def infer_answer_type(question):
    """CLOSED for yes/no questions; choice questions ("A or B?") are OPEN.

    A yes/no question starts with an auxiliary verb or "any"/"anything", either at the start
    or after a leading clause ("Besides the mass, are there ..."). Rule fixed on VQA-RAD dev.
    """
    q = question.casefold()
    if ' or ' in f' {q} ':
        return 'OPEN'
    for clause in [q] + q.split(',')[1:]:
        words = re.findall(r"[a-z]+", clause)
        if words and (words[0] in CLOSED_STARTS or words[0] in ('any', 'anything')):
            return 'CLOSED'
    return 'OPEN'


def instructions(stage, prompts, answer_type):
    fmt = prompts['answer_format_' + answer_type.lower()]
    if stage in ('S1', 'S4', 'S1F'):
        return prompts['S1_' + answer_type.lower()]
    if stage in G_STAGES:
        return prompts['G_prefix'] + ' ' + prompts['S1_' + answer_type.lower()]
    if stage == 'B1u':
        return prompts['B1u_' + answer_type.lower()]
    if stage == 'S2':
        return prompts['S2_cot'].replace('{answer_format}', fmt)
    if stage == 'S3_answer':
        return prompts['S3_answer'].replace('{answer_format}', fmt)
    if stage in ('B5', 'B3', 'B3m'):
        return prompts[{'B5': 'B5', 'B3': 'B3_answer', 'B3m': 'B3m'}[stage]].replace('{answer_format}', fmt)
    if stage == 'D':
        return prompts['D_describe']
    if stage == 'B3s_guide':
        return prompts['B3s_guide']
    if stage == 'B3s_answer':
        return prompts['B3s_answer'].replace('{answer_format}', fmt)
    if stage.startswith('P1.'):
        return prompts[f'P_B1_{answer_type.lower()}_{stage[3:]}']
    if stage.startswith('P2.'):
        return prompts[f'P_B2_{stage[3:]}'].replace('{answer_format}', fmt)
    return prompts[stage]


def build_request(record, stage, prompts, max_tokens, previous=None, harness='v6'):
    """harness 'v6': system message + JSON user text + image after text (the first frozen protocol).
    harness 'native': no system message; image first; raw question, then the same instructions,
    in the user turn. Same instructions and caps, so only the packaging differs."""
    if harness not in HARNESSES:
        raise ValueError('Unknown harness ' + harness)
    answer_type = infer_answer_type(record['question'])
    if stage in REPRO_STAGES:
        return {'stage': stage, 'inferred_answer_type': answer_type,
                'instructions': prompts['R0_system_medical'] if stage == 'R0s' else '',
                'text': record['question'].strip() + ' ' + prompts['R0_slake_suffix'],
                'image_first': True, 'image_path': record['image_path'], 'image_sha256': record['image_sha256'],
                'max_new_tokens': max_tokens[stage]}
    fields = {'question': record['question']}
    if stage == 'S3_answer':
        if previous is None:
            raise ValueError('S3_answer requires the S3_observe output')
        fields['visual_observations'] = previous
    if stage == 'B3':
        if previous is None:
            raise ValueError('B3 requires the describer guide (D)')
        fields['question_guide'] = previous
    if stage == 'B3s_answer':
        if previous is None:
            raise ValueError('B3s_answer requires the B3s_guide output')
        fields['own_question_guide'] = previous
    req = {'stage': stage, 'inferred_answer_type': answer_type,
           'instructions': instructions(stage, prompts, answer_type),
           'text': json.dumps(fields, ensure_ascii=False),
           'image_path': record['image_path'] if stage in IMAGE_STAGES else None,
           'image_sha256': record['image_sha256'] if stage in IMAGE_STAGES else None,
           'max_new_tokens': max_tokens_for(stage, max_tokens)}
    if stage == 'S1F':
        req['image_transform'] = 'hflip'
    if stage in G_STAGES:
        crop = f"data/{record['dataset']}/crops/{record['sample_id']}_{G_STAGES[stage]}.png"
        req.update(extra_image_path=crop, extra_image_sha256=sha(PROJECT/crop))
    if harness == 'native':
        text = record['question'].strip()
        if stage == 'S3_answer':
            text += '\n\nVisual observations (written earlier from the same image): ' + previous
        if stage == 'B3':
            text += '\n\nGuide to the question (written earlier by another model that did not see the image): ' + previous
        if stage == 'B3s_answer':
            text += '\n\nYour guide to the question (written earlier by you from the same image): ' + previous
        req.update(harness='native', image_first=True, instructions='',
                   text=text + '\n\n' + req['instructions'])
    return req


def visible_text(generated):
    """Strip MedGemma's thought segment. Returns None if the thought never closed."""
    text = generated
    if THOUGHT_START in text:
        if THOUGHT_END not in text:
            return None
        text = text.split(THOUGHT_END, 1)[1]
    return text.strip()


def first_line_done(generated):
    """True once a short-answer stage has produced a complete first answer line.

    Used to stop generation early (v5, dev): MedGemma's greedy decoding often loops after the
    first line ("Lungs\nHeart\nAorta\n...") until the token cap. parse_short reads only the first
    non-empty line, so stopping there leaves answers unchanged. An unfinished thought never stops.
    """
    text = generated
    if THOUGHT_START in text:
        if THOUGHT_END not in text:
            return False
        text = text.split(THOUGHT_END, 1)[1]
    lines = text.lstrip().split('\n')  # keep the trailing newline that ends the first line
    # A bare label line ("answer", "Final answer:") is not the answer itself (v6, dev: 2 MedGemma S3 answers).
    while len(lines) > 1 and is_label_line(lines[0]):
        lines = lines[1:]
        while len(lines) > 1 and not lines[0].strip():
            lines = lines[1:]
    return len(lines) > 1 and bool(lines[0].strip())


def is_label_line(line):
    return re.fullmatch(r'\W*(final\s+)?answer\W*', line.strip(), flags=re.I) is not None


def unwrap_json_answer(text):
    try:
        obj = json.loads(text)
    except ValueError:
        return text
    if isinstance(obj, dict) and list(obj) == ['answer'] and isinstance(obj['answer'], str):
        return obj['answer'].strip()
    return text


def parse_short(text, answer_type):
    """Final-answer parser for format-constrained stages."""
    text = unwrap_json_answer(text.strip())
    if answer_type == 'CLOSED':
        m = re.search(r'\b(yes|no)\b', text.casefold())
        return m.group(1) if m else None
    line = next((l for l in text.splitlines() if l.strip() and not is_label_line(l)), '')
    line = re.sub(r'^\s*\**\s*answer\s*\**\s*:\s*\**', '', line, flags=re.I).strip()
    line = line.strip('*"\'` ').rstrip('.').strip()
    return line or None


def parse_cot(text, answer_type):
    """Last "answer:" anywhere (also "Final Answer:" or mid-line); unwraps "The final answer is" and \\boxed{}.

    Rules widened on dev (v2) after inline and boxed final answers were missed.
    """
    matches = re.findall(r'answer\W*:\s*(.+)$', text, flags=re.I | re.M)
    if not matches:
        return None
    final = re.sub(r'^the final answer is\s*', '', matches[-1].strip(), flags=re.I)
    boxed = re.search(r'\\boxed\{([^{}]*)\}', final)
    if boxed:
        final = boxed.group(1)
    return parse_short(final.strip('$ '), answer_type)


def parse_json_object(text):
    """First {...} object in the text (allows ```json fences); None if absent or invalid. Never repaired."""
    m = re.search(r'\{.*\}', text, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def parse_b5(text, answer_type):
    """(answer, look_for). An "uncertain" answer is kept as "uncertain" (scored wrong, like C0)."""
    obj = parse_json_object(text)
    if obj is None or not isinstance(obj.get('answer'), str) or not isinstance(obj.get('look_for'), str):
        return None, None
    look_for = obj['look_for'].strip() or None
    if normalize(obj['answer']).strip('."') in ('uncertain', 'unknown'):
        return 'uncertain', look_for
    return parse_short(obj['answer'], answer_type), look_for


def stage_extras(stage, visible, answer_type):
    """Extra parsed fields stored next to the answer (not used for scoring)."""
    if stage == 'B5' and visible is not None:
        return {'look_for': parse_b5(visible, answer_type)[1]}
    return {}


def parse_stage(stage, visible, answer_type):
    if stage in ('S0', 'C0', 'B0n', 'C0n'):
        return unwrap_json_answer(visible) or None
    if stage == 'B1u':
        first = next((l for l in unwrap_json_answer(visible.strip()).splitlines() if l.strip()), '')
        if normalize(first).strip('."\'*` ') == 'uncertain':
            return 'uncertain'
        return parse_short(visible, answer_type)
    if stage in ('S3_observe', 'D', 'B3s_guide'):
        return visible or None
    if stage == 'B5':
        return parse_b5(visible, answer_type)[0]
    if stage in ('S2', 'B3m') or stage in REPRO_STAGES or stage.startswith('P2.'):
        return parse_cot(visible, answer_type)  # also matches the report's "Final Answer: X"
    return parse_short(visible, answer_type)


def majority_vote(answers):
    """Most common normalized answer; ties go to the earliest sample. None votes are ignored."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    counts = collections.Counter(normalize(a) for a in valid)
    best = max(counts.values())
    return next(a for a in valid if counts[normalize(a)] == best)
