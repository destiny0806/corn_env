from __future__ import annotations

import copy
import json
import os
import time
from typing import Any, Dict, List, Optional, Set, TypedDict

from kg_clean import config as cfg

from .step_07_auditor import audit_results, build_secondary_question
from .step_08_answer_synthesizer import synthesize_answer
from .step_06_fusion import fuse_candidates
from .step_01_llm_task_planner import build_task_plan
from .step_00_schemas import (
    VIEW_ENTITY,
    VIEW_KG,
    VIEW_PATH,
    VIEW_RELATION,
    VIEW_VECTOR,
    view_enabled,
)
from .step_02_sub_question import (
    build_sub_question_plans,
    compact_sub_plans_for_output,
    tag_main_question_candidates,
    tag_sub_question_candidates,
)
from .views import (
    EntityConstraintViewRetriever,
    KGEvidenceViewRetriever,
    PathViewRetriever,
    RelationViewRetriever,
    VectorViewRetriever,
)
from .views.step_06_path_view import PathVerifier, VERIFY_ALPHA, VERIFY_ENABLED
from .log_utils import log, log_section, preview
from .weather_context import today_shanghai


class RetrievalState(TypedDict, total=False):
    question: str
    plan: Dict[str, Any]
    sub_question_plans: List[Dict[str, Any]]
    candidates_by_view: Dict[str, List[Dict[str, Any]]]
    fused_results: List[Dict[str, Any]]
    audit: Dict[str, Any]
    weather: Dict[str, Any] | None
    answer: Dict[str, Any]
    secondary_done: bool
    view_counts: Dict[str, int]


class AgenticRetrievalPipeline:
    """多智能体协作检索流程。

    节点：
    1. 任务感知智能体：LLM 生成检索计划，可拆分子问题
    2. 检索智能体：执行主问题检索；R13 使用 Direct Evidence + Section 向量路线
    3. 融合智能体：统一 evidence_uid + 共识融合 + 子问题覆盖奖励
    4. 验证智能体：LLM 审核、冲突检查、二次检索建议
    5. 生成智能体：基于证据生成答案
    """

    def __init__(
        self,
        *,
        milvus_uri: str = "",
        collection_name: str = "",
        model_path: str = "",
        metric_type: str = "COSINE",
        use_llm_planner: bool = True,
        use_llm_auditor: bool = True,
        use_llm_synthesizer: bool = True,
        fallback_rule_plan: bool = True,
        vector_top_k: int = 10,
        entity_top_k: int = 10,
        relation_top_k: int = 10,
        path_top_k: int = 10,
        final_top_k: int = 10,
        candidate_limit: int = 1200,
        max_secondary_retrieval: int = 1,
        enable_sub_questions: bool = True,
        max_sub_questions: int = 3,
        sub_question_top_k: int = 5,
        strict_views: bool = False,
        enabled_views: Optional[List[str]] = None,
        fusion_mode: str | None = None,
        fusion_view_weights: Optional[Dict[str, float]] = None,
        fusion_rrf_k: Optional[int] = None,
        reranker: Any | None = None,
        fusion_top_k: int | None = None,
        weather_service: Any | None = None,
        enable_weather_planning: bool = False,
        current_date_override: str | None = None,
        verbose: bool = True,
    ):
        self.verbose = verbose
        self.use_llm_planner = use_llm_planner
        self.use_llm_auditor = use_llm_auditor
        self.use_llm_synthesizer = use_llm_synthesizer
        self.fallback_rule_plan = fallback_rule_plan
        self.vector_top_k = vector_top_k
        self.entity_top_k = entity_top_k
        self.relation_top_k = relation_top_k
        self.path_top_k = path_top_k
        self.final_top_k = final_top_k
        self.max_secondary_retrieval = max_secondary_retrieval
        self.enable_sub_questions = enable_sub_questions
        self.max_sub_questions = max_sub_questions
        self.sub_question_top_k = sub_question_top_k
        self.strict_views = strict_views
        valid_views = {VIEW_VECTOR, VIEW_ENTITY, VIEW_RELATION, VIEW_PATH, VIEW_KG}
        unknown_views = set(enabled_views or []) - valid_views
        if unknown_views:
            raise ValueError(f"未知检索视图: {sorted(unknown_views)}")
        self.enabled_views: Optional[Set[str]] = set(enabled_views) if enabled_views is not None else None
        self.fusion_mode = fusion_mode or cfg.FUSION_MODE
        self.fusion_view_weights = dict(fusion_view_weights or cfg.FUSION_VIEW_WEIGHTS)
        self.fusion_rrf_k = int(fusion_rrf_k or cfg.FUSION_RRF_K)
        self.reranker = reranker
        self.fusion_top_k = max(
            1,
            int(fusion_top_k) if fusion_top_k is not None else int(final_top_k),
        )
        self.weather_service = weather_service
        self.enable_weather_planning = bool(
            enable_weather_planning and weather_service is not None
        )
        self.current_date_override = str(current_date_override or "").strip() or None

        # 只初始化本次运行实际启用的检索器。R13 固定为 vector_view，
        # 因此不会加载路径索引、Neo4j 图视图或额外的 BGE 实例。
        requested_views = self.enabled_views

        def wants(view_name: str) -> bool:
            return requested_views is None or view_name in requested_views

        needs_encoder = any(wants(view) for view in (VIEW_VECTOR, VIEW_RELATION, VIEW_KG))
        self.vector_view = (
            VectorViewRetriever(
                milvus_uri=milvus_uri,
                collection_name=collection_name,
                model_path=model_path,
                metric_type=metric_type,
                verbose=verbose,
            )
            if needs_encoder
            else None
        )
        self.entity_view = (
            EntityConstraintViewRetriever(candidate_limit=candidate_limit, verbose=verbose)
            if wants(VIEW_ENTITY)
            else None
        )
        # 路径视图：索引缺失（例如尚未为该数据集建索引）时降级为禁用，不影响其它视图。
        self.path_view = None
        if wants(VIEW_PATH):
            try:
                self.path_view = PathViewRetriever(verbose=verbose)
            except Exception as exc:
                log(verbose, "WARN", "STEP-09 PIPELINE", "路径视图索引加载失败，已禁用", error=repr(exc))
        # 向量视图与其它图检索视图共享同一个 BGEEncoder，确保单进程只加载一份模型。
        shared_encoder = self.vector_view.encoder if self.vector_view is not None else None
        self.relation_view = (
            RelationViewRetriever(
                candidate_limit=candidate_limit,
                encoder=shared_encoder,
                verbose=verbose,
            )
            if wants(VIEW_RELATION)
            else None
        )
        # 图证据视图：实体约束 + 关系谓词合并后的统一视图（约束-松弛 + 统一打分）。
        self.kg_view = (
            KGEvidenceViewRetriever(
                candidate_limit=candidate_limit,
                encoder=shared_encoder,
                verbose=verbose,
            )
            if wants(VIEW_KG)
            else None
        )
        log(self.verbose, "INIT", "STEP-09 PIPELINE", "Pipeline 初始化完成", vector_top_k=vector_top_k, entity_top_k=entity_top_k, relation_top_k=relation_top_k, final_top_k=final_top_k, fusion_top_k=self.fusion_top_k, reranker=bool(self.reranker), candidate_limit=candidate_limit, max_secondary_retrieval=max_secondary_retrieval, enable_sub_questions=enable_sub_questions, max_sub_questions=max_sub_questions, sub_question_top_k=sub_question_top_k, strict_views=strict_views, enabled_views=sorted(self.enabled_views) if self.enabled_views is not None else "planner", fusion_mode=self.fusion_mode, fusion_view_weights=self.fusion_view_weights, fusion_rrf_k=self.fusion_rrf_k)

    def _is_view_enabled(self, plan: Dict[str, Any], view_name: str) -> bool:
        if self.enabled_views is not None:
            return view_name in self.enabled_views
        return view_enabled(plan, view_name)

    def _effective_plan(self, plan: Dict[str, Any]) -> Dict[str, Any]:
        """为固定视图实验生成副本，不修改共享的原始 planner 结果。"""
        effective = copy.deepcopy(plan)
        if self.enabled_views is not None:
            effective["ablation_enabled_views"] = sorted(self.enabled_views)
        return effective

    def _merge_state(self, base: RetrievalState, update: RetrievalState) -> RetrievalState:
        out: RetrievalState = dict(base)
        for k, v in update.items():
            if k == "candidates_by_view":
                merged = dict(out.get("candidates_by_view", {}))
                for view, rows in (v or {}).items():
                    merged[view] = (merged.get(view) or []) + (rows or [])
                out["candidates_by_view"] = merged
            else:
                out[k] = v
        return out

    def plan_node(self, state: RetrievalState) -> RetrievalState:
        question = state["question"]
        log_section(self.verbose, "STEP-01 PLANNER", "任务感知智能体")
        plan = build_task_plan(
            question,
            use_llm=self.use_llm_planner,
            fallback_rule=self.fallback_rule_plan,
            verbose=self.verbose,
            enable_weather_planning=self.enable_weather_planning,
            current_date=self.current_date_override or today_shanghai().isoformat(),
        )
        if self.verbose:
            log(True, "INFO", "STEP-01 PLANNER", "任务计划摘要", intent=plan.get("intent"), answer_type=plan.get("answer_type"), need_clarification=plan.get("need_clarification"), target_event_types=plan.get("target_event_types"), query_terms_count=len(plan.get("query_terms") or []), sub_questions_count=len(plan.get("sub_questions") or []))
            print(json.dumps(plan, ensure_ascii=False, indent=2))
        plan = self._clarify_fallback(plan)

        return {"plan": self._effective_plan(plan)}

    def weather_node(self, state: RetrievalState) -> RetrievalState:
        if not self.enable_weather_planning or self.weather_service is None:
            return {"weather": None}
        request = (state.get("plan") or {}).get("weather_request") or {}
        if not request.get("needed"):
            return {"weather": None}
        log_section(self.verbose, "STEP-01B WEATHER", "实时天气上下文")
        try:
            weather = self.weather_service.resolve(request)
            log(
                self.verbose,
                "OK",
                "STEP-01B WEATHER",
                "天气上下文获取完成",
                status=(weather or {}).get("status"),
                location=request.get("location"),
                date=request.get("date"),
                forecast_days=request.get("forecast_days"),
            )
            return {"weather": weather}
        except Exception as exc:
            log(
                self.verbose,
                "WARN",
                "STEP-01B WEATHER",
                "天气获取失败，继续执行问答",
                error=repr(exc),
            )
            return {
                "weather": {
                    "status": "error",
                    "request": request,
                    "source": "weather",
                    "values": {},
                    "missing": ["weather_api_failed"],
                    "summary_text": "实时天气获取失败，本次回答不使用天气数据。",
                }
            }

    def _clarify_fallback(self, plan: Dict[str, Any]) -> Dict[str, Any]:
        """把 need_clarification 从「短路开关」降级为「纯语义兜底」。

        原设计：planner 判定问题信息不足 -> 直接反问，完全不检索。
        在单轮检索/评测场景下这等于放弃：农业集 1000 题里有 64 题
        （6.4%）因此返回零候选，而其中指代省略型问题（例如"发病初期
        叶片上会出现哪些症状？"）的 gold chunk 在纯语义检索下 top-10
        命中率仍有 62.5%。

        降级后的行为：
          * 保留 query_terms，用向量视图做纯语义检索（无实体约束）
          * 依赖实体锚点的 kg / path 视图跳过（无锚点既无意义又昂贵）
          * 澄清提示保留在 clarifying_question 字段，仅作附注
        用 KG_CLARIFY_FALLBACK=0 可关闭该行为，回到原来的短路逻辑。
        """

        if not plan.get("need_clarification"):
            return plan

        if os.getenv("KG_CLARIFY_FALLBACK", "1") != "1":
            return plan

        downgraded = dict(plan)

        downgraded["clarification_fallback"] = True
        downgraded["need_clarification"] = False
        downgraded["clarifying_question"] = plan.get("clarifying_question") or ""

        terms = [
            str(t).strip()
            for t in (plan.get("query_terms") or [])
            if str(t).strip()
        ]

        if not terms:
            question = str(
                plan.get("rewritten_question")
                or plan.get("original_question")
                or ""
            ).strip()
            if question:
                terms = [question]

        downgraded["query_terms"] = terms

        log(
            self.verbose,
            "INFO",
            "STEP-01 PLANNER",
            "need_clarification 降级为纯语义兜底检索",
            query_terms_count=len(terms),
            clarifying_question=downgraded["clarifying_question"],
        )

        return downgraded

    def clarification_node(self, state: RetrievalState) -> RetrievalState:
        plan = state["plan"]
        answer = {
            "answer": plan.get("clarifying_question") or "请补充问题中的关键信息。",
            "reasoning_summary": "任务感知智能体判断问题信息不足，因此先追问用户，而不是直接检索。",
            "used_evidence_uids": [],
            "used_doc_ids": [],
            "covered_sub_questions": [],
            "confidence": 0.0,
            "insufficient_evidence": True,
            "missing_information": plan.get("missing_slots", []),
        }
        return {"answer": answer}

    def _retrieve_one_plan(
        self,
        plan: Dict[str, Any],
        *,
        top_k_vector: int,
        top_k_entity: int,
        top_k_relation: int,
        top_k_path: int = 10,
        top_k_kg: int | None = None,
        relation_max_level: int | None = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        # KG 视图的候选预算单独解析：调用方未显式给出时沿用 top_k_path，
        # 保持与改造前逐位一致的默认行为，同时避免两份预算被隐式绑定。
        kg_budget = top_k_path if top_k_kg is None else top_k_kg

        out: Dict[str, List[Dict[str, Any]]] = {
            VIEW_VECTOR: [], VIEW_ENTITY: [], VIEW_RELATION: [], VIEW_PATH: [], VIEW_KG: [],
        }

        def run_view(view_name: str, func):
            started = time.time()
            log(self.verbose, "START", "STEP-03/04/05 RETRIEVAL", "开始执行检索视图", view=view_name, top_k={VIEW_VECTOR: top_k_vector, VIEW_ENTITY: top_k_entity, VIEW_RELATION: top_k_relation, VIEW_PATH: top_k_path, VIEW_KG: kg_budget}.get(view_name))
            try:
                out[view_name] = func()
                log(self.verbose, "OK", "STEP-03/04/05 RETRIEVAL", "检索视图完成", view=view_name, candidates=len(out[view_name] or []), elapsed=f"{time.time()-started:.3f}s")
            except Exception as exc:
                if self.strict_views:
                    raise
                out[view_name] = []
                if self.verbose:
                    log(True, "WARN", "STEP-03/04/05 RETRIEVAL", "检索视图失败，已跳过", view=view_name, error=repr(exc), elapsed=f"{time.time()-started:.3f}s")

        if self.vector_view is not None and self._is_view_enabled(plan, VIEW_VECTOR):
            run_view(VIEW_VECTOR, lambda: self.vector_view.retrieve(plan, top_k=top_k_vector))
        # 纯语义兜底：没有实体锚点时，实体/关系/路径/图证据视图既无意义
        # 又开销大，直接跳过，只保留向量视图。
        anchor_free = bool(plan.get("clarification_fallback"))

        if self.entity_view is not None and (not anchor_free) and self._is_view_enabled(plan, VIEW_ENTITY):
            run_view(VIEW_ENTITY, lambda: self.entity_view.retrieve(plan, top_k=top_k_entity))
        if self.relation_view is not None and (not anchor_free) and self._is_view_enabled(plan, VIEW_RELATION):
            run_view(VIEW_RELATION, lambda: self.relation_view.retrieve(plan, top_k=top_k_relation, max_level=relation_max_level))
        if self.path_view is not None and (not anchor_free) and self._is_view_enabled(plan, VIEW_PATH):
            run_view(VIEW_PATH, lambda: self.path_view.retrieve(plan, top_k=top_k_path))
        if self.kg_view is not None and (not anchor_free) and self._is_view_enabled(plan, VIEW_KG):
            run_view(VIEW_KG, lambda: self.kg_view.retrieve(plan, top_k=kg_budget))
        return out

    def retrieval_node(self, state: RetrievalState) -> RetrievalState:
        plan = state["plan"]
        candidates_by_view: Dict[str, List[Dict[str, Any]]] = {
            VIEW_VECTOR: [], VIEW_ENTITY: [], VIEW_RELATION: [], VIEW_PATH: [], VIEW_KG: [],
        }

        if self.verbose:
            log_section(True, "STEP-03/04/05 RETRIEVAL", "主问题检索")

        main_rows = self._retrieve_one_plan(
            plan,
            top_k_vector=self.vector_top_k,
            top_k_entity=self.entity_top_k,
            top_k_relation=self.relation_top_k,
            top_k_path=self.path_top_k,
            top_k_kg=self.path_top_k,
        )
        for view, rows in main_rows.items():
            candidates_by_view[view].extend(tag_main_question_candidates(rows, plan))

        sub_plans: List[Dict[str, Any]] = []
        if self.enable_sub_questions:
            sub_plans = build_sub_question_plans(plan, max_sub_questions=self.max_sub_questions, verbose=self.verbose)
            if self.verbose:
                log_section(True, "STEP-02 SUBQ", f"子问题检索计划数={len(sub_plans)}")
                for p in sub_plans:
                    print(f"  - {p.get('sub_question_id')}: {p.get('rewritten_question')}")

            for sub_plan in sub_plans:
                if self.verbose:
                    log_section(True, "STEP-03/04/05 RETRIEVAL", f"子问题检索 {sub_plan.get('sub_question_id')}: {preview(sub_plan.get('rewritten_question'), 160)}")
                sub_rows = self._retrieve_one_plan(
                    sub_plan,
                    top_k_vector=self.sub_question_top_k,
                    top_k_entity=self.sub_question_top_k,
                    top_k_relation=self.sub_question_top_k,
                    top_k_path=self.sub_question_top_k,
                )
                for view, rows in sub_rows.items():
                    candidates_by_view[view].extend(tag_sub_question_candidates(rows, sub_plan))

        return {
            "candidates_by_view": candidates_by_view,
            "sub_question_plans": compact_sub_plans_for_output(sub_plans),
        }

    # Backward-compatible individual node methods for debugging.
    def vector_node(self, state: RetrievalState) -> RetrievalState:
        plan = state["plan"]
        if self.vector_view is None or not self._is_view_enabled(plan, VIEW_VECTOR):
            return {"candidates_by_view": {VIEW_VECTOR: []}}
        return {"candidates_by_view": {VIEW_VECTOR: tag_main_question_candidates(self.vector_view.retrieve(plan, top_k=self.vector_top_k), plan)}}

    def entity_node(self, state: RetrievalState) -> RetrievalState:
        plan = state["plan"]
        if self.entity_view is None or not self._is_view_enabled(plan, VIEW_ENTITY):
            return {"candidates_by_view": {VIEW_ENTITY: []}}
        return {"candidates_by_view": {VIEW_ENTITY: tag_main_question_candidates(self.entity_view.retrieve(plan, top_k=self.entity_top_k), plan)}}

    def relation_node(self, state: RetrievalState) -> RetrievalState:
        plan = state["plan"]
        if self.relation_view is None or not self._is_view_enabled(plan, VIEW_RELATION):
            return {"candidates_by_view": {VIEW_RELATION: []}}
        return {"candidates_by_view": {VIEW_RELATION: tag_main_question_candidates(self.relation_view.retrieve(plan, top_k=self.relation_top_k), plan)}}

    def fusion_node(self, state: RetrievalState) -> RetrievalState:
        log_section(self.verbose, "STEP-06 FUSION", "融合智能体")
        fusion_limit = max(int(self.final_top_k), int(self.fusion_top_k))
        fused = fuse_candidates(
            state.get("candidates_by_view", {}),
            state["plan"],
            top_k=fusion_limit,
            fusion_mode=self.fusion_mode,
            view_weights=self.fusion_view_weights,
            rrf_k=self.fusion_rrf_k,
            verbose=self.verbose,
        )
        if VERIFY_ENABLED and self.path_view is not None and fused:
            verifier = getattr(self, "_path_verifier", None)
            if verifier is None:
                verifier = PathVerifier(self.path_view)
                self._path_verifier = verifier
            before_top1 = fused[0].get("chunk_uid")
            fused = verifier.verify(state["plan"], fused)
            log(
                self.verbose, "OK", "STEP-06 FUSION", "路径一致性重排完成",
                alpha=VERIFY_ALPHA, before_top1=before_top1,
                after_top1=fused[0].get("chunk_uid") if fused else None,
                reachable=sum(1 for item in fused if item.get("path_verify_hop")),
            )
        if self.reranker is not None and fused:
            try:
                reranked = self.reranker.rerank(
                    question=state["question"],
                    plan=state["plan"],
                    candidates=fused,
                    top_k=self.final_top_k,
                )
                if reranked:
                    fused = reranked
                    log(
                        self.verbose,
                        "OK",
                        "STEP-06 RERANK",
                        "QCR-3 排序完成",
                        candidates=len(fused),
                        top1_chunk=fused[0].get("chunk_uid"),
                    )
            except Exception as exc:
                log(
                    self.verbose,
                    "WARN",
                    "STEP-06 RERANK",
                    "QCR-3 重排不可用，回退 R13 融合结果",
                    error=repr(exc),
                )
        fused = fused[: max(1, int(self.final_top_k))]
        return {"fused_results": fused}

    def audit_node(self, state: RetrievalState) -> RetrievalState:
        audit = audit_results(
            state["plan"],
            state.get("fused_results", []),
            use_llm=self.use_llm_auditor,
            verbose=self.verbose,
        )
        return {"audit": audit}

    def synthesize_node(self, state: RetrievalState) -> RetrievalState:
        plan = state["plan"]
        if plan.get("need_clarification"):
            return self.clarification_node(state)
        plan_for_answer = dict(plan)
        plan_for_answer["sub_question_plans"] = state.get("sub_question_plans", [])
        audited = (state.get("audit") or {}).get("audited_results") or state.get("fused_results", [])
        answer = synthesize_answer(
            plan_for_answer,
            audited,
            use_llm=self.use_llm_synthesizer,
            verbose=self.verbose,
            weather_context=state.get("weather"),
        )
        return {"answer": answer}

    def _secondary_retrieval_if_needed(self, state: RetrievalState) -> RetrievalState:
        secondary_count = 0
        while (
            secondary_count < self.max_secondary_retrieval
            and state.get("audit", {}).get("need_secondary_retrieval")
        ):
            secondary_count += 1
            if self.verbose:
                log_section(True, "SECONDARY", f"证据不足，执行第 {secondary_count} 次二次检索")

            sec_plan = copy.deepcopy(state["plan"])
            sec_q = build_secondary_question(sec_plan, state.get("audit", {}))
            sec_plan["rewritten_question"] = sec_q
            sec_plan["query_terms"] = list(dict.fromkeys(
                (sec_plan.get("query_terms") or [])
                + (sec_plan.get("relation_hints") or [])
                + (sec_plan.get("target_event_types") or [])
                + (state.get("audit", {}).get("secondary_query_terms") or [])
            ))
            sec_plan["sub_questions"] = []

            sec_rows = self._retrieve_one_plan(
                sec_plan,
                top_k_vector=max(self.sub_question_top_k, 5),
                top_k_entity=max(self.sub_question_top_k, 5),
                top_k_relation=max(self.sub_question_top_k, 5),
                relation_max_level=2,
            )
            for view, rows in sec_rows.items():
                tagged = []
                for row in rows:
                    item = dict(row)
                    item["question_scope"] = "secondary_retrieval"
                    item["source_questions"] = list(dict.fromkeys((item.get("source_questions") or []) + [sec_q]))
                    item["reasons"] = list(dict.fromkeys((item.get("reasons") or []) + ["secondary_retrieval"]))
                    tagged.append(item)
                current = dict(state.get("candidates_by_view", {}))
                current[view] = (current.get(view) or []) + tagged
                state["candidates_by_view"] = current

            state["secondary_done"] = True
            state = self._merge_state(state, self.fusion_node(state))
            state = self._merge_state(state, self.audit_node(state))
        return state

    def run_sequential(self, question: str) -> RetrievalState:
        state: RetrievalState = {"question": question, "secondary_done": False, "candidates_by_view": {}}
        state = self._merge_state(state, self.plan_node(state))
        if state["plan"].get("need_clarification"):
            state = self._merge_state(state, self.clarification_node(state))
            return state

        state = self._merge_state(state, self.weather_node(state))
        state = self._merge_state(state, self.retrieval_node(state))
        state = self._merge_state(state, self.fusion_node(state))
        state = self._merge_state(state, self.audit_node(state))
        state = self._secondary_retrieval_if_needed(state)
        state = self._merge_state(state, self.synthesize_node(state))
        return state

    def run_with_plan(self, question: str, plan: Dict[str, Any]) -> RetrievalState:
        """使用外部预计算计划运行；消融实验用它确保 planner 只调用一次。"""
        state: RetrievalState = {
            "question": question,
            "plan": self._effective_plan(plan),
            "secondary_done": False,
            "candidates_by_view": {},
        }
        if state["plan"].get("need_clarification"):
            return self._merge_state(state, self.clarification_node(state))
        state = self._merge_state(state, self.weather_node(state))
        state = self._merge_state(state, self.retrieval_node(state))
        state = self._merge_state(state, self.fusion_node(state))
        state = self._merge_state(state, self.audit_node(state))
        state = self._secondary_retrieval_if_needed(state)
        return self._merge_state(state, self.synthesize_node(state))

    def prepare_plan(self, question: str) -> Dict[str, Any]:
        """Run only the planner and return its normalized plan."""
        state: RetrievalState = {
            "question": question,
            "secondary_done": False,
            "candidates_by_view": {},
        }
        state = self._merge_state(state, self.plan_node(state))
        return copy.deepcopy(state.get("plan") or {})

    def run_with_cached_retrieval(
        self,
        question: str,
        plan: Dict[str, Any],
        *,
        fused_results: List[Dict[str, Any]],
        audit: Dict[str, Any],
        sub_question_plans: Optional[List[Dict[str, Any]]] = None,
        view_counts: Optional[Dict[str, int]] = None,
        secondary_done: bool = True,
        answer_override: Optional[Dict[str, Any]] = None,
    ) -> RetrievalState:
        """Reuse retrieval/fusion/audit while refreshing weather and the answer."""
        if not fused_results:
            return self.run_with_plan(question, plan)
        state: RetrievalState = {
            "question": question,
            "plan": self._effective_plan(plan),
            "secondary_done": bool(secondary_done),
            "candidates_by_view": {},
        }
        if state["plan"].get("need_clarification"):
            return self._merge_state(state, self.clarification_node(state))
        state = self._merge_state(state, self.weather_node(state))
        state["fused_results"] = copy.deepcopy(fused_results)
        state["audit"] = copy.deepcopy(audit or {})
        state["sub_question_plans"] = copy.deepcopy(sub_question_plans or [])
        state["view_counts"] = dict(view_counts or {})
        if answer_override is not None:
            state["answer"] = copy.deepcopy(answer_override)
            return state
        return self._merge_state(state, self.synthesize_node(state))

    def retrieve_with_plan(self, question: str, plan: Dict[str, Any]) -> RetrievalState:
        """仅执行检索，不审核、不生成答案；供检索指标评估复用。

        注意：这里同样要过一遍 _clarify_fallback —— 评测链路是
        评测脚本 -> retrieve_with_plan(冻结 plan)，并不经过 plan_node，
        漏掉这一步就会保留原来的「need_clarification 直接返回空」行为。
        """
        plan = self._clarify_fallback(plan)
        state: RetrievalState = {
            "question": question,
            "plan": self._effective_plan(plan),
            "secondary_done": False,
            "candidates_by_view": {},
        }
        if state["plan"].get("need_clarification"):
            return state
        return self._merge_state(state, self.retrieval_node(state))

    def run_langgraph(self, question: str) -> RetrievalState:
        try:
            from langgraph.graph import END, StateGraph
        except Exception:
            if self.verbose:
                log(True, "WARN", "STEP-09 PIPELINE", "未安装 langgraph，自动使用顺序执行模式；pip install langgraph 后可启用图执行")
            return self.run_sequential(question)

        graph = StateGraph(RetrievalState)
        graph.add_node("plan", self.plan_node)
        graph.add_node("clarify", self.clarification_node)
        graph.add_node("weather", self.weather_node)
        graph.add_node("retrieve", self.retrieval_node)
        graph.add_node("fusion", self.fusion_node)
        graph.add_node("audit", self.audit_node)

        def after_plan(state: RetrievalState) -> str:
            if state.get("plan", {}).get("need_clarification"):
                return "clarify"
            return "weather" if self.enable_weather_planning else "retrieve"

        graph.set_entry_point("plan")
        graph.add_conditional_edges(
            "plan",
            after_plan,
            {"clarify": "clarify", "weather": "weather", "retrieve": "retrieve"},
        )
        graph.add_edge("clarify", END)
        graph.add_edge("weather", "retrieve")
        graph.add_edge("retrieve", "fusion")
        graph.add_edge("fusion", "audit")
        # Do not synthesize inside the graph. Secondary retrieval may still be needed.
        # We synthesize after optional secondary retrieval below, so the final answer
        # always uses the latest audited evidence.
        graph.add_edge("audit", END)

        app = graph.compile()
        init: RetrievalState = {"question": question, "secondary_done": False, "candidates_by_view": {}}
        state = app.invoke(init)

        if state.get("plan", {}).get("need_clarification"):
            return state

        # Secondary retrieval is kept outside the graph to avoid complex graph loops during debugging.
        state = self._secondary_retrieval_if_needed(state)
        state = self._merge_state(state, self.synthesize_node(state))
        return state

    def run(self, question: str, *, use_langgraph: bool = True) -> RetrievalState:
        start = time.time()
        if self.verbose:
            log_section(True, "STEP-09 PIPELINE", "Agentic Retrieval Pipeline v6.2 启动")
            log(True, "INFO", "STEP-09 PIPELINE", "问题输入", question_preview=preview(question, 240), question_len=len(question or ""))
        state = self.run_langgraph(question) if use_langgraph else self.run_sequential(question)
        if self.verbose:
            log_section(True, "STEP-09 PIPELINE", "最终答案")
            print(json.dumps(state.get("answer", {}), ensure_ascii=False, indent=2))
            log(True, "DONE", "STEP-09 PIPELINE", "Pipeline 执行完成", total_elapsed=f"{time.time()-start:.3f}s", final_results=len(state.get("fused_results") or []), secondary_done=state.get("secondary_done"))
        return state
