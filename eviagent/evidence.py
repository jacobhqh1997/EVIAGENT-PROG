"""Source eligibility, traceable extraction, and evidence guidance."""
from .interface import MODALITIES, PAIRS, PHASES


def eligible_records(records, stage, cutoff):
    """Screen records using the availability timestamp supplied by the caller."""
    return [
        record for record in records
        if record.get('phase') in PHASES[stage]
        and record.get('available_time') is not None
        and record['available_time'] <= cutoff
        and record.get('kind') not in {'consent', 'risk_disclosure'}
    ]


def attach_sources(fact, candidates, records):
    """Link an extracted fact to matching text in its eligible source records."""
    references = fact.get('evidence_ids', [])
    if not references:
        raise ValueError('An extracted fact needs source references')
    evidence = []
    for reference in references:
        passage = candidates[reference]
        text = records[passage['record_id']]['text']
        start, end = passage['start'], passage['end']
        if not 0 <= start < end <= len(text) or text[start:end] != passage['quote']:
            raise ValueError('The quoted passage does not match its source')
        evidence.append(passage)
    return {**fact, 'evidence': evidence}


def compile_priors(package):
    facts = package['facts']; active = package['availability']
    observed = {t['id'] for t in package['inputs']['tab'] if t['observed']}
    usable = [f for f in facts if f['id'] in observed]
    intra = {m: [] for m in MODALITIES}
    routed = {'ct': [], 'wsi': []}
    for f in usable:
        kinds = {e.get('kind') for e in f['evidence']}
        field = f['field']
        if kinds & {'radiology'} or field.startswith(('imaging_', 'clinical_t', 'clinical_n')) or field == 'prior_treatment':
            routed['ct'].append(f)
        if kinds & {'pathology', 'final_pathology'} or field.startswith(('pathologic_', 'pathology_', 'biopsy_')) or field in ('final_grade', 'variant_histology', 'lvi', 'margin', 'prior_treatment'):
            routed['wsi'].append(f)
    for m in ('ct', 'wsi'):
        if active[m]['active']:
            for f in routed[m]:
                intra[m].append({'text': f"{f['field']}={f['value']}; state={f['state']}; phase={f['phase']}; specimen={f.get('specimen_or_episode', 'unknown')}",
                                 'fact_ids': [f['id']], 'scope': 'patient_stage_context'})
    for m in ('text', 'tab'):
        if active[m]['active']:
            for f in usable:
                if m == 'text' and not any(f['id'] in t['fact_ids'] for t in package['inputs']['text']):
                    continue
                intra[m].append({'text': f"Interpret {f['field']} as {f['state']} in {f['phase']}; specimen={f.get('specimen_or_episode', 'unknown')}; unit={f.get('unit') or 'not_applicable'}.",
                                 'fact_ids': [f['id']], 'scope': 'observation_context'})
    inter = []
    for a, b in PAIRS:
        if not (active[a]['active'] and active[b]['active']):
            continue
        if (a, b) == ('ct', 'wsi'):
            refs = sorted({f['id'] for m in ('ct', 'wsi') for f in routed[m]})
            text = 'Relate CT and diagnostic WSI at the patient and assessment level using their treatment and specimen contexts.'
            kind = 'different_observation_context'
        elif (a, b) == ('text', 'tab'):
            refs = sorted({fid for t in package['inputs']['text'] for fid in t['fact_ids']} & observed)
            text = 'Narrative spans and extracted fields share these observations; retain their common source identity.'
            kind = 'shared_observation'
        else:
            refs = sorted({f['id'] for f in routed[a]})
            text = f'Use source-linked {a.upper()} report and clinical context with the available image features at patient-stage scope.'
            kind = 'source_context'
        if refs:
            inter.append({'pair': [a, b], 'type': kind, 'text': text, 'fact_ids': refs,
                          'scope': 'patient_stage_context'})
    statuses = '; '.join(f"{m}={active[m]['reason']}" for m in MODALITIES)
    gen = [{'text': f"Stage={package['stage']}; {statuses}. Preserve observation time and specimen identity during fusion.",
            'fact_ids': [], 'scope': 'availability_context'}]
    return {'intra': intra, 'inter': inter, 'gen': gen, 'method': 'deterministic_source_context'}
