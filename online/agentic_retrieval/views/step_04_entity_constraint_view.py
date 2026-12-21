from __future__ import annotations

from typing import Any, Dict, List

from ..log_utils import log, log_section, preview
from ..step_00_schemas import VIEW_ENTITY
from .step_00_neo4j_common import fetch_fact_rows, rows_to_candidates

class EntityConstraintViewRetriever:
    """Constraint-first entity/slot KG fact retrieval.

    Explicit crop/disease/location/time conflicts are removed first.  The
    remaining Fact rows are ordered lexicographically by required-slot
    coverage, strong entity matches, text mentions, event type and query-term
    tie-breakers, then grouped into unique Evidence candidates.
    """

    source_view = VIEW_ENTITY

    def __init__(self, *, candidate_limit: int = 1200, verbose: bool = True):
        self.candidate_limit = candidate_limit
        self.verbose = verbose
        log(self.verbose, "INIT", "STEP-04 ENTITY", "EntityConstraintViewRetriever 初始化", candidate_limit=candidate_limit)

    def retrieve(self, plan: Dict[str, Any], *, top_k: int = 10) -> List[Dict[str, Any]]:
        log_section(self.verbose, "STEP-04 ENTITY", "Fact + constraint-first entity retrieval")
        log(self.verbose, "INFO", "STEP-04 ENTITY", "检索参数", top_k=top_k, candidate_limit=self.candidate_limit, intent=plan.get("intent"), target_event_types=plan.get("target_event_types"), query_terms_count=len(plan.get("query_terms") or []), question=preview(plan.get("rewritten_question") or plan.get("original_question"), 160))
        rows = fetch_fact_rows(plan, candidate_limit=self.candidate_limit, mode="entity", verbose=self.verbose)
        candidates = rows_to_candidates(rows, plan, source_view=self.source_view, mode="entity", top_k=top_k, verbose=self.verbose)
        log(self.verbose, "OK", "STEP-04 ENTITY", "实体约束视图检索完成", raw_rows=len(rows), candidates=len(candidates), top_k=top_k)
        return candidates
