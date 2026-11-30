"""Evidence-driven repair policy, separate from clinical extraction tools.

Select retrieval, source rechecking, normalization, or abstention from the field state.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class FieldState:
    retrieval: str = 'not_searched'
    extraction: str = 'not_run'
    phase_resolved: bool = True
    specimen_required: bool = False
    specimen_linked: bool = True
    standardized: bool = False
    repair_rounds: int = 0
    llm_calls: int = 0
    previous_evidence_hash: str | None = None
    evidence_hash: str | None = None
    polarity_rechecked: bool = False


@dataclass(frozen=True)
class Action:
    tool: str
    reason: str
    terminal: bool = False


def next_action(state, max_repairs=2, max_llm_calls=4):
    if state.extraction=='supported' and state.standardized and state.phase_resolved and (not state.specimen_required or state.specimen_linked):
        return Action('emit_prior','supported_and_standardized',True)
    if state.retrieval=='no_eligible_source':
        return Action('retain_unknown','no_eligible_source',True)
    if state.llm_calls>=max_llm_calls or state.repair_rounds>=max_repairs:
        return Action('retain_unknown','budget_exhausted',True)
    if not state.phase_resolved:
        return Action('resolve_episode_time','phase_unresolved')
    if state.specimen_required and not state.specimen_linked:
        return Action('link_specimen','specimen_unlinked')
    if state.retrieval=='not_searched':
        return Action('retrieve','initial_field_search')
    if state.extraction=='contradictory' and not state.polarity_rechecked:
        return Action('recheck_source','explicit_value_state_feedback')
    same=state.evidence_hash is not None and state.evidence_hash==state.previous_evidence_hash
    if state.repair_rounds and same:
        return Action('retain_unknown','no_new_evidence_after_expansion',True)
    if state.retrieval=='insufficient' or state.extraction in ('unsupported','contradictory','unknown'):
        return Action('expand_local_retrieval','add_field_synonyms_document_neighbors_or_alternate_report')
    if state.extraction=='not_run':
        return Action('extract_facts','eligible_evidence_ready')
    if state.extraction=='supported':
        return Action('standardize','normalize_units_categories_and_anatomy')
    raise ValueError('Unsupported controller state')
