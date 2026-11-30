"""Lexical and semantic retrieval over stage-eligible source passages."""
from collections import Counter
import math
import re


def field_source_allowed(candidate, field):
    """Apply caller-provided source section filters before ranking."""
    sections = field.get('sections')
    return not sections or candidate.get('report_section') in sections


def tokenize(text):
    """Chinese bigrams plus Latin tokens, without an English tokenizer dependency."""
    tokens = re.findall(r'[a-z0-9]+', text.lower())
    for run in re.findall(r'[\u4e00-\u9fff]+', text):
        tokens.extend(run[i:i+2] for i in range(max(1, len(run)-1)))
    return tokens


def deduplicate_candidates(scored_candidates):
    """Share identical text within one record, preserving all source offsets."""
    kept = {}
    for candidate in sorted(scored_candidates, key=lambda c:(-c['retrieval_score'],c['id'])):
        key = (candidate['record_id'], candidate['quote'], candidate['phase'],candidate.get('available_time'))
        occurrence = {k:candidate[k] for k in ('id','record_id','start','end')}
        if key not in kept:
            kept[key] = dict(candidate, source_occurrences=[occurrence])
        else:
            kept[key]['source_occurrences'].append(occurrence)
    return list(kept.values())


def retrieve_field(candidates, field, top_k=6, per_record_limit=2, semantic_scores=None, semantic_weight=.35, deduplicate=False):
    """BM25/alias retrieval, optionally fused with cached cosine similarities.

    Semantic scores must be keyed by candidate ID and computed against this
    field query. No embedding service is called during retrieval.
    """
    eligible = [c for c in candidates if c['kind'] in field['kinds'] and c['phase'] in field['phases']
                and field_source_allowed(c, field)]
    if not eligible:
        return []
    counts = [Counter(tokenize(c['quote'])) for c in eligible]
    lengths = [sum(x.values()) for x in counts]
    average = max(sum(lengths)/len(lengths), 1.)
    query = set(tokenize(' '.join([field['label'], *field['aliases']])))
    df = Counter(t for doc in counts for t in doc)
    scored = []
    for c, doc, length in zip(eligible, counts, lengths):
        bm25 = sum(math.log(1+(len(counts)-df[t]+.5)/(df[t]+.5))*
                   doc[t]*2.2/(doc[t]+1.2*(.25+.75*length/average)) for t in query if doc[t])
        hits = sum(alias.lower() in c['quote'].lower() for alias in field['aliases'])
        lexical = bm25/(1+bm25) if bm25 else 0.
        lexical = min(1., lexical + .1*min(hits, 2))
        semantic = None if semantic_scores is None else semantic_scores.get(c['id'])
        if semantic is not None and (not math.isfinite(semantic) or not -1 <= semantic <= 1):
            raise ValueError('Expected finite cosine similarity')
        if not hits and not bm25 and (semantic is None or semantic <= 0):
            continue
        score = lexical if semantic is None else (1-semantic_weight)*lexical + semantic_weight*max(0., semantic)
        scored.append(dict(c, field=field['name'], retrieval_score=score,
                           lexical_score=lexical, semantic_score=semantic))
    scored.sort(key=lambda c:(-c['retrieval_score'], c['id']))
    if deduplicate:
        scored = deduplicate_candidates(scored)
    selected = []
    records = Counter()
    for c in scored:
        if records[c['record_id']] >= per_record_limit:
            continue
        # Overlapping windows in the same report are one piece of evidence.
        if any(c['record_id']==p['record_id'] and min(c['end'],p['end'])>max(c['start'],p['start']) for p in selected):
            continue
        selected.append(c)
        records[c['record_id']] += 1
        if len(selected) == top_k:
            break
    return selected


def fact_response_schema(field):
    """Schema for the field-level extraction response."""
    value = {'type':'string'}
    if field.get('allowed_values'):
        value['enum'] = field['allowed_values']
    fact = {'type':'object', 'additionalProperties':False,
        'required':['value','state','event_time','specimen_or_episode','evidence_ids'],
        'properties':{'value':value,
            'state':{'type':'string','enum':['present', 'absent', 'planned', 'performed', 'uncertain', 'conflicting']},
            'event_time':{'type':['string','null']},
            'specimen_or_episode':{'type':['string','null']},
            'evidence_ids':{'type':'array','minItems':1,'items':{'type':'string'}}}}
    if field.get('attributes_schema'):
        fact['required'].append('attributes')
        fact['properties']['attributes'] = field['attributes_schema']
    return {'type':'object', 'additionalProperties':False, 'required':['facts'],
            'properties':{'facts':{'type':'array','items':fact}}}
