"""Compile source-linked observations into spatial queries."""
import torch
from .interface import WSI_STAGES

CONCEPTS = ('tumor_phenotype', 'tumor_muscle_context', 'ct_context')
STATES = ('uncertain', 'present', 'absent')
PHASES = ('preoperative', 'operative_day', 'postoperative')
VALUES = ('unknown', 'high', 'low', 'invasive', 'noninvasive')
MUSCLE_DEPTHS = {'muscularis_propria', 'superficial_muscularis_propria', 'deep_muscularis_propria'}


def observation_queries(fact):
    """Do not turn a presumed T1, LVI, or margin statement into a location."""
    field, value = fact['field'], fact.get('value')
    if field == 'final_grade' and value in ('high', 'low'):
        return [('tumor_phenotype', value)]
    if field == 'pathology_diagnosis_detail':
        attrs = fact.get('attributes', {})
        if attrs.get('organ') != 'bladder' or attrs.get('histology') != 'urothelial':
            return []
        result = [('tumor_phenotype', attrs['grade'] if attrs.get('grade') in ('high', 'low') else 'unknown')]
        if attrs.get('invasion_depth') in MUSCLE_DEPTHS:
            result.append(('tumor_muscle_context', 'invasive'))
        return result
    if field == 'detrusor_invasion':
        return [('tumor_muscle_context', {'present': 'invasive', 'absent': 'noninvasive'}.get(value, 'unknown'))]
    if field == 'detrusor_sampling':
        return [('tumor_muscle_context', 'unknown')]
    return []


def compile_prior_queries(package):
    facts = {f['id']: f for f in package['facts']}
    result = {'ct': [], 'wsi': []}
    for modality in result:
        if not package['availability'][modality]['active']:
            continue
        if modality == 'wsi' and package['stage'] not in WSI_STAGES:
            continue
        seen = {}
        for index, card in enumerate(package['priors']['intra'][modality]):
            linked = [facts[fid] for fid in card['fact_ids']]
            if modality == 'ct':
                if not linked:
                    continue
                states = {f['state'] for f in linked}
                state = 'uncertain' if states & {'uncertain', 'conflicting', 'not_documented', 'planned'} else 'absent' if states == {'absent'} else 'present'
                phase = max((f['phase'] for f in linked), key=PHASES.index)
                result[modality].append(dict(concept='ct_context', state=state, phase=phase,
                    value='unknown', prior_index=index, fact_ids=card['fact_ids'],
                    scope='primary_tumor_and_crop_context; no_node_mask'))
                continue
            for fact in linked:
                # The WSI asset is the definitive surgical specimen, not an
                # earlier biopsy whose grade may differ.
                if fact['phase'] not in ('operative_day', 'postoperative'):
                    continue
                state = fact['state'] if fact['state'] in STATES else 'uncertain'
                for concept, value in observation_queries(fact):
                    sources=tuple(sorted({e.get('record_id') for e in fact.get('evidence',[])}))
                    key = (concept,state,fact['phase'],value,fact.get('specimen_or_episode'),sources)
                    if key in seen:
                        if fact['id'] not in seen[key]['fact_ids']:seen[key]['fact_ids'].append(fact['id'])
                        continue
                    row=dict(concept=concept, state=state, phase=fact['phase'],
                        value=value, prior_index=index, fact_ids=[fact['id']],
                        scope='coarse_tissue_context; not_patch_diagnosis')
                    result[modality].append(row);seen[key]=row
    return result


def tensorize_queries(package, priors):
    compiled = compile_prior_queries(package)
    encoded = {}
    for modality, rows in compiled.items():
        tokens = priors['intra'][modality]['tokens']
        indices = torch.tensor([r['prior_index'] for r in rows], dtype=torch.long, device=tokens.device)
        slots = {name: torch.tensor([[vocabulary.index(r[name]) for r in rows]], dtype=torch.long, device=tokens.device)
                 for name, vocabulary in [('concept', CONCEPTS), ('state', STATES), ('phase', PHASES), ('value', VALUES)]}
        encoded[modality] = dict(prior_indices=indices[None],
            mask=torch.ones(1, len(rows), dtype=torch.bool, device=tokens.device), slots=slots)
    return compiled, encoded
