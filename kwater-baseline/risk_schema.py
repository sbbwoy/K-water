"""The VLM predicts two integer scores. Submission formatting expands them."""
from label_schema import validate as validate_target

FIELDS = ('scene_state', 'hazards', 'scene_note')
HAZARD_FIELDS = ('code', 'evidence', 'prevention')
LIKELIHOOD = {1: '최하', 2: '하', 3: '중', 4: '상', 5: '최상'}
SEVERITY = {1: '소', 2: '중', 3: '대', 4: '최대'}
BANDS = ((3, '매우낮음'), (6, '낮음'), (8, '보통'),
         (12, '약간높음'), (15, '높음'), (20, '매우높음'))


def valid_score(value, labels):
    return type(value) is int and value in labels


def risk_level(likelihood, severity):
    if not valid_score(likelihood, LIKELIHOOD) or not valid_score(severity, SEVERITY):
        raise ValueError('Invalid risk scores')
    score = likelihood * severity
    return {
        'likelihood': {'label': LIKELIHOOD[likelihood], 'score': likelihood},
        'severity': {'label': SEVERITY[severity], 'score': severity},
        'risk': {'label': next(label for limit, label in BANDS if score <= limit), 'score': score},
    }


def target_only(target):
    out = {k: target[k] for k in FIELDS}
    out['hazards'] = []
    for hazard in target['hazards']:
        level = hazard['risk_level']
        out['hazards'].append({
            **{key: hazard[key] for key in HAZARD_FIELDS},
            'likelihood_score': level['likelihood']['score'],
            'severity_score': level['severity']['score'],
        })
    return out


def validate_prediction(prediction):
    if not isinstance(prediction, dict) or set(prediction) != set(FIELDS):
        return ['Expected scene_state, hazards and scene_note']
    hazards = prediction['hazards']
    if not isinstance(hazards, list):
        return ['hazards must be a list']
    expected = {*HAZARD_FIELDS, 'likelihood_score', 'severity_score'}
    for index, hazard in enumerate(hazards):
        if not isinstance(hazard, dict) or set(hazard) != expected:
            return [f'hazards[{index}] has invalid keys']
        if not valid_score(hazard['likelihood_score'], LIKELIHOOD):
            return [f'hazards[{index}].likelihood_score must be an integer from 1 to 5']
        if not valid_score(hazard['severity_score'], SEVERITY):
            return [f'hazards[{index}].severity_score must be an integer from 1 to 4']
    core = {**prediction, 'schema_version': '4.1', 'sample_id': 'prediction'}
    core['hazards'] = [{key: hazard[key] for key in HAZARD_FIELDS} for hazard in hazards]
    return validate_target(core)
