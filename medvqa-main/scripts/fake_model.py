"""Deterministic stand-in model for offline pipeline tests. Its outputs are not results."""


class FakeModel:
    def generate(self, req, sampling=None, stop_at_first_line=False):
        stage = req['stage']
        if stage == 'B5':
            text = '{"look_for": "the liver", "answer": "%s"}' % ('yes' if req['inferred_answer_type'] == 'CLOSED' else 'uncertain')
        elif stage == 'B3s_guide':
            text = 'Asks about the fake organ; look at the upper left of the image.'
        elif stage == 'D':
            text = 'The question asks about a fake organ; inspect the fake region.'
        elif stage == 'S3_observe':
            text = 'Observation: a fake structure is visible.'
        elif stage in ('R0', 'R0s'):
            text = 'Fake argument.\nFinal Answer: ' + ('Yes' if req['inferred_answer_type'] == 'CLOSED' else 'Liver')
        elif stage == 'B3m':
            text = 'Summary: a fake axial CT.\nAnswer: ' + ('yes' if req['inferred_answer_type'] == 'CLOSED' else 'liver')
        elif stage == 'S2' or stage.startswith('P2.'):
            text = 'Step 1: fake reasoning.\nAnswer: ' + ('yes' if req['inferred_answer_type'] == 'CLOSED' else 'liver')
        elif req['inferred_answer_type'] == 'CLOSED':
            text = 'Yes.' if not sampling or sampling['seed'] % 3 else 'no'
        else:
            text = 'Liver.'
        return text, {'input_tokens': 10, 'output_tokens': len(text.split())}

    def score(self, req, candidates):
        bonus = 1.0 if req['image_path'] else 0.0
        return {c: -1.0 - i + (bonus if c.lower() == 'yes' else 0.0) for i, c in enumerate(candidates)}
