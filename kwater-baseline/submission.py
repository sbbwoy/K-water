"""Convert image-model predictions to challenge submission rows."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from risk_schema import HAZARD_FIELDS, risk_level, validate_prediction
from scripts.common import write_jsonl
from scripts.rag import LawRetriever


def format_submission(rows, laws, examples, output):
    if not rows:
        raise ValueError('No predictions to format')
    ids = set()
    invalid = []
    for row in rows:
        sid = row.get('sample_id')
        if not isinstance(sid, str) or not sid.strip() or sid in ids:
            raise ValueError(f'Prediction has a missing or duplicate sample_id: {sid!r}')
        ids.add(sid)
        errors = validate_prediction(row.get('prediction'))
        if errors:
            invalid.append(f'{sid}: {errors[0]}')
    if invalid:
        raise ValueError(f'{len(invalid)} invalid model outputs. ' + '; '.join(invalid[:5]))
    if not laws:
        raise ValueError('The law corpus is empty')
    retriever = LawRetriever(laws, examples)
    final_rows = []
    for row in rows:
        raw = row['prediction']
        hazards = []
        for h in raw['hazards']:
            hazard = {key: h[key] for key in HAZARD_FIELDS}
            hazard['risk_level'] = risk_level(h['likelihood_score'], h['severity_score'])
            hazard['related_laws'] = retriever.select(hazard, raw['scene_note'])[:1]
            hazards.append(hazard)
        final_rows.append({'sample_id': row['sample_id'], 'prediction': {**raw, 'hazards': hazards}})
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix='.submission-', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write_jsonl(temporary, final_rows)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return len(final_rows)
