"""Official Gemini Developer API adapter; no paid endpoint or model fallback."""
import base64
import os
import re


def safe_error_details(error):
    """Retain provider diagnostics without credentials, headers or request bodies."""
    message = str(getattr(error, 'message', '') or '')
    for name in ('GEMINI_API_KEY', 'GOOGLE_API_KEY'):
        secret = os.environ.get(name)
        if secret:
            message = message.replace(secret, '[REDACTED]')
    message = re.sub(r'AIza[\w-]+', '[REDACTED]', message)
    message = re.sub(r'(?i)((?:[?&]|\b)(?:key|api_key|x-goog-api-key)\s*=\s*)[^\s&]+',
                     r'\1[REDACTED]', message)
    return {'provider_message': message[:2000]}


def resolve_key():
    """Resolve explicit keys, rejecting ambiguous projects instead of guessing."""
    gemini = os.environ.get('GEMINI_API_KEY')
    google = os.environ.get('GOOGLE_API_KEY')
    if gemini and google and gemini != google:
        raise ValueError('GEMINI_API_KEY and GOOGLE_API_KEY differ; unset one to select a single project')
    if not (gemini or google):
        raise ValueError('Set GEMINI_API_KEY (or GOOGLE_API_KEY) locally. No API calls made.')
    return gemini or google


def make_client(cfg, key, transport=None):
    from google import genai
    from google.genai import types
    options = {'base_url': cfg['base_url'], 'api_version': 'v1beta',
               'timeout': cfg['timeout_seconds'] * 1000,
               'retry_options': types.HttpRetryOptions(attempts=1)}
    if transport is not None:
        options['client_args'] = {'transport': transport}
    # Explicit Developer API mode overrides any ambient Vertex AI configuration.
    return genai.Client(api_key=key, vertexai=False, http_options=types.HttpOptions(**options))


def request_from_common(request, cfg):
    """Convert the allowlisted request; preview images keep a local-path marker."""
    parts = []
    for message in request['input']:
        for part in message['content']:
            if part['type'] == 'input_text':
                parts.append({'text': part['text']})
            elif part['type'] == 'input_image':
                url = part['image_url']
                if url.startswith('LOCAL_IMAGE:'):
                    parts.append({'inline_data': {'mime_type': 'image/jpeg', 'data': url}})
                else:
                    parts.append({'inline_data': {'mime_type': 'image/jpeg', 'data': url.split(',', 1)[1]}})
    if cfg['model'] == 'gemini-3.8-flash':
        return {'model': request['model'], 'contents': [{'role': 'user', 'parts': parts}],
                'config': {'system_instruction': request['instructions'],
                           'max_output_tokens': request['max_output_tokens'],
                           'thinking_config': {'thinking_level': cfg['thinking_level'], 'include_thoughts': False},
                           'automatic_function_calling': {'disable': True}}}
    return {'model': request['model'], 'contents': [{'role': 'user', 'parts': parts}],
            'config': {'system_instruction': request['instructions'], 'temperature': request['temperature'],
                       'max_output_tokens': request['max_output_tokens'], 'candidate_count': 1,
                       'seed': cfg['seed'], 'thinking_config': {'thinking_budget': cfg['thinking_budget'], 'include_thoughts': False},
                       'automatic_function_calling': {'disable': True}}}


def generate(client, request):
    from google.genai import types
    parts = []
    for part in request['contents'][0]['parts']:
        if 'text' in part:
            parts.append(types.Part.from_text(text=part['text']))
        else:
            data = part['inline_data']['data']
            if data.startswith('LOCAL_IMAGE:'):
                raise ValueError('Offline image placeholders cannot be sent to the API')
            parts.append(types.Part.from_bytes(data=base64.b64decode(data, validate=True), mime_type='image/jpeg'))
    return client.models.generate_content(model=request['model'],
        contents=[types.Content(role='user', parts=parts)], config=types.GenerateContentConfig(**request['config']))


def parse_response(response):
    data = response.model_dump(mode='json', exclude_none=True)
    candidates = data.get('candidates') or []
    first = candidates[0] if candidates else {}
    parts = (first.get('content') or {}).get('parts') or []
    visible_parts = [p for p in parts if not p.get('thought') and 'text' in p]
    text = ''.join(p['text'] for p in visible_parts)
    finish = first.get('finish_reason')
    feedback = data.get('prompt_feedback') or {}
    blocked = feedback.get('block_reason') not in [None, '', 'BLOCK_REASON_UNSPECIFIED']
    refusal = blocked or finish in ['SAFETY', 'BLOCKLIST', 'PROHIBITED_CONTENT', 'SPII', 'RECITATION', 'IMAGE_SAFETY']
    status = 'refusal' if refusal else ('completed' if finish == 'STOP' and text.strip() else 'incomplete')
    raw_usage = data.get('usage_metadata')
    usage = None
    if raw_usage:
        usage = {'input_tokens': raw_usage.get('prompt_token_count', 0),
                 'output_tokens': raw_usage.get('candidates_token_count', 0) + raw_usage.get('thoughts_token_count', 0),
                 'thought_tokens': raw_usage.get('thoughts_token_count', 0),
                 'total_tokens': raw_usage.get('total_token_count'), 'provider_usage': raw_usage}
    return {'status': status, 'raw_output': text, 'parsed_answer': text.strip() if status == 'completed' else None,
            'response_model': data.get('model_version'), 'response_id': data.get('response_id'),
            'visible_output_blocks': visible_parts, 'usage': usage, 'finish_reason': finish,
            'prompt_feedback': feedback, 'safety_ratings': first.get('safety_ratings'),
            'incomplete_details': None if status == 'completed' else {'finish_reason': finish, 'prompt_feedback': feedback}}
