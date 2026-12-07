"""Internal VLM schema and mapping to competition hazard codes."""
SCENE_STATES=('hazard','no_visible_hazard')
CODE_MAP = {
    "fall_height": "fall_height", "slip_trip": "slip_trip",
    "struck_crushed": "struck_by_lifting", "caught_in_machine": "caught_in_machine",
    "collision_contact": "other", "electrical_energy": "electrical_energy",
    "fire_thermal": "fire_explosion", "hazardous_exposure": "chemical_exposure",
    "confined_space": "confined_space", "drowning_inundation": "drowning_inundation",
    "thermal_weather": "thermal_weather",
}
CODES = tuple(CODE_MAP)
MAX_HAZARDS=3
MAX_TEXT_LEN={'evidence':240,'prevention':480,'scene_note':240}

def validate(target):
    if not isinstance(target,dict):return ['target은 객체여야 한다.']
    errors=[]
    required={'schema_version','sample_id','scene_state','hazards','scene_note'}
    if set(target)!=required:errors.append('target 필드 구성이 4.1 형식과 다르다.')
    if target.get('schema_version')!='4.1':errors.append('schema_version은 4.1이어야 한다.')
    if not isinstance(target.get('sample_id'),str) or not target['sample_id'].strip():errors.append('sample_id가 비어 있다.')
    if target.get('scene_state') not in SCENE_STATES:errors.append('scene_state는 위험 또는 안위험이어야 한다.')
    def check_text(value,label):
        limit=MAX_TEXT_LEN[label.rsplit('.',1)[-1]]
        if not isinstance(value,str) or not value.strip() or len(value)>limit:
            errors.append(f'{label}는 비어 있지 않은 {limit}자 이내 문자열이어야 한다.')
    check_text(target.get('scene_note'),'scene_note')
    hazards=target.get('hazards')
    if not isinstance(hazards,list):return errors+['hazards는 배열이어야 한다.']
    if len(hazards)>MAX_HAZARDS:errors.append('위험 항목은 최대 3개이다.')
    if target.get('scene_state')=='hazard' and not hazards:errors.append('위험 장면의 hazards가 비어 있다.')
    if target.get('scene_state')=='no_visible_hazard' and hazards:errors.append('안위험 장면에는 hazards가 없어야 한다.')
    seen=set()
    for i,hazard in enumerate(hazards):
        if not isinstance(hazard,dict):errors.append(f'hazards[{i}]는 객체여야 한다.');continue
        if set(hazard)!={'code','evidence','prevention'}:errors.append(f'hazards[{i}]에는 code/evidence/prevention만 있어야 한다.')
        code=hazard.get('code')
        if not isinstance(code,str) or code not in CODES:errors.append(f'hazards[{i}]의 위험 코드가 잘못됐다.')
        elif code in seen:errors.append(f'hazards[{i}]의 위험 코드가 중복됐다.')
        else:seen.add(code)
        for key in ('evidence','prevention'):check_text(hazard.get(key),f'hazards[{i}].{key}')
    return errors
