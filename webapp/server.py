#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""适禾 demo web server.

The web entry point is frozen to the R13 retrieval configuration and exposes
the existing plan -> retrieve -> fuse -> audit -> synthesize flow to the browser.
"""
from __future__ import annotations

import base64
import hmac
import json
import os
import secrets
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_private_env(path: Path) -> None:
    """Load local service credentials without overriding explicit env vars."""
    try:
        if not path.is_file():
            return
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except Exception as exc:
        print(f"[WEBAPP][ENV] failed to load {path.name}: {exc}", flush=True)


_load_private_env(ROOT / ".env")


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return bool(default)
    return raw in {"1", "true", "yes", "on"}

# Default runtime configuration. Override through environment variables.
os.environ.setdefault("KG_DOMAIN_PROFILE", "agri")
os.environ.setdefault("KG_MILVUS_URI", str(ROOT / "data" / "milvus.db"))
os.environ.setdefault("KG_MILVUS_COLLECTION", "chunks")
os.environ.setdefault("KG_NEO4J_URI", "bolt://localhost:7687")
os.environ.setdefault("KG_MAX_LLM_CALLS", "0")

# Web 入口固定为 R13。检索开关在导入 kg_clean.config 与检索视图之前冻结，
# 避免旧 .env 中残留的 VKP / Keypoint / 条件重排开关悄悄改变主结果。
R13_RETRIEVAL_ENV = {
    "KG_VECTOR_ROUTES": "direct,section",
    "KG_VECTOR_VARIANTS": "full",
    "KG_VECTOR_CONSENSUS": "0",
    "KG_VECTOR_SLOT_RERANK": "0",
    "KG_VECTOR_CONDITION_MODE": "off",
    "KG_GRAPH_COVERAGE": "0",
    "KG_FUSION_MODE": "simple_rrf",
}
for _key, _value in R13_RETRIEVAL_ENV.items():
    _previous = os.environ.get(_key)
    if _previous is not None and _previous.strip().lower() != _value:
        print(
            f"[WEBAPP][R13] overriding {_key}={_previous!r} with {_value!r}",
            flush=True,
        )
    os.environ[_key] = _value

# Web 场景需要真正的多轮追问：信息不足时先反问，而不是降级为纯语义检索。
os.environ["KG_CLARIFY_FALLBACK"] = "0"

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from kg_clean import config as cfg
from kg_clean.llm_client import configure_llm_runtime, get_llm_runtime_status
from online.agentic_retrieval.step_00_schemas import (
    VIEW_VECTOR,
    normalize_weather_request,
)
from online.agentic_retrieval.step_09_pipeline import AgenticRetrievalPipeline
from online.agentic_retrieval.weather_context import (
    build_weather_service_from_env,
    today_shanghai,
)
from webapp.kb_ingestion import (
    DocumentIngestionRegistry,
    InvalidTransition,
    InvalidUpload,
    RevisionConfirmationRequired,
)
from webapp.kb_publication import KnowledgePublicationManager, PublicationError
from webapp.kb_fact_review import (
    FactReviewError,
    FactReviewStore,
)
from webapp.kb_normalization_review import (
    NormalizationReviewError,
    NormalizationReviewStore,
)
from webapp.kb_release import (
    ReleaseError,
    read_release,
    release_dir,
    update_release_meta,
    validate_release,
)
from webapp.kb_edit_draft import (
    DraftConflictError,
    DraftEditError,
    KnowledgeBaseDraftStore,
)
from webapp.kb_risk_review import (
    KnowledgeRiskReviewStore,
    RiskReviewError,
)
from webapp.auth import (
    authenticate_account,
    get_experience_account,
    get_public_account,
    list_public_accounts,
)
from webapp.knowledge_base import KnowledgeBaseStore, KnowledgeBaseUnavailable, _search_text
from webapp.import_audit import ImportAuditLog, SlidingWindowLimiter
from webapp.knowledge_graph import (
    GraphUnavailable,
    KnowledgeGraphStore,
)
from webapp.readiness import (
    STATUS_BLOCKED,
    STATUS_CONFIGURED,
    STATUS_DEGRADED,
    STATUS_READY,
    build_readiness,
    component,
)


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
APP_VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip() if (ROOT / "VERSION").is_file() else "dev"
R13_CONFIG_FINGERPRINT = sha256(
    json.dumps(R13_RETRIEVAL_ENV, ensure_ascii=False, sort_keys=True).encode("utf-8")
).hexdigest()[:16]
R13_CONFIG_ID = f"R13-direct-section-{R13_CONFIG_FINGERPRINT}"


def _resolve_kb_dataset_dir() -> Path:
    """Resolve the read-only KB dataset without copying the corpus."""
    configured = os.getenv("WEB_KB_DATASET_DIR", "").strip()
    if configured:
        candidate = Path(configured).expanduser()
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        return candidate

    local_candidate = ROOT / "data" / "knowledge_base"
    if (local_candidate / "01_documents.json").is_file():
        return local_candidate
    return local_candidate


PLAN_DIR = ROOT / "outputs" / "llm_planner_cache_scrqa_v2" / "plans"
DEMO_PLAN_DIR = Path(
    os.getenv("WEB_DEMO_PLAN_DIR", str(BASE_DIR / "demo_plans"))
)
QA_PATH = Path(
    os.getenv(
        "WEB_QA_PATH",
        str(ROOT / "data" / "qa" / "qa.jsonl"),
    )
)
DOCS_PATH = Path(
    os.getenv(
        "WEB_DOCS_PATH",
        str(ROOT / "data" / "knowledge_base" / "documents.json"),
    )
)
KB_DATASET_DIR = _resolve_kb_dataset_dir()
KB_STORE = KnowledgeBaseStore(KB_DATASET_DIR)
GRAPH_STORE = KnowledgeGraphStore(KB_DATASET_DIR)
KB_INGESTION = DocumentIngestionRegistry(
    KB_DATASET_DIR,
    import_dir=os.getenv("WEB_KB_IMPORT_DIR", "").strip() or None,
    manifest_path=os.getenv("WEB_KB_MANIFEST_PATH", "").strip() or None,
)
KB_DRAFT_STORE = KnowledgeBaseDraftStore(KB_INGESTION.import_dir)
KB_RISK_REVIEW = KnowledgeRiskReviewStore(KB_INGESTION.import_dir)
_release_root_value = os.getenv("WEB_KB_RELEASE_ROOT", "").strip()
KB_RELEASE_ROOT = (
    Path(_release_root_value).expanduser()
    if _release_root_value
    else KB_INGESTION.import_dir / "releases"
)
if not KB_RELEASE_ROOT.is_absolute():
    KB_RELEASE_ROOT = ROOT / KB_RELEASE_ROOT
KB_PUBLICATION = KnowledgePublicationManager(
    KB_DATASET_DIR,
    release_root=KB_RELEASE_ROOT,
    state_dir=KB_INGESTION.import_dir,
)
KB_FACT_REVIEW = FactReviewStore(KB_RELEASE_ROOT)
KB_NORMALIZATION_REVIEW = NormalizationReviewStore(KB_RELEASE_ROOT)
RUNTIME_DATA_LOCK = threading.RLock()
RUNTIME_DATA: Optional[Dict[str, Any]] = None
EVIDENCE_PAGE_MAP_PATH = Path(
    os.getenv(
        "WEB_EVIDENCE_PAGE_MAP",
        str(ROOT / "data" / "knowledge_base" / "evidence_page_map.jsonl"),
    )
)
EVIDENCE_PATH = Path(
    os.getenv(
        "WEB_EVIDENCE_PATH",
        str(ROOT / "data" / "knowledge_base" / "evidence.jsonl"),
    )
)
BGE_HEALTH_URL = os.getenv("WEB_BGE_HEALTH_URL", "http://127.0.0.1:8001/health")
DEFAULT_MODEL_PATH = os.getenv(
    "KG_BGE_MODEL_PATH",
    str(ROOT / "models" / "bge-large-zh"),
)
DEFAULT_WEATHER_LOCATION = os.getenv("WEB_DEFAULT_LOCATION", "郑州市")
WEATHER_MODE = os.getenv("WEATHER_MODE", "live").strip().lower() or "live"
WEATHER_SCENARIO_DATE = os.getenv("WEATHER_SCENARIO_DATE", "").strip()
WEATHER_SCENARIO_LABEL = (
    os.getenv("WEATHER_SCENARIO_LABEL", "天气").strip()
    or "天气"
)

QCR3_ENABLED = _env_flag("KG_QCR3_ENABLED", True)
QCR3_MODEL_DIR = Path(
    os.getenv(
        "KG_QCR3_MODEL_DIR",
        str(ROOT / "runtime" / "models" / "qcr3_v1_2_m3"),
    )
).expanduser().resolve()
QCR3_CE_MODEL_PATH = Path(
    os.getenv(
        "KG_QCR3_CE_MODEL_PATH",
        str(ROOT / "models" / "bge-reranker-v2-m3"),
    )
).expanduser().resolve()
QCR3_CACHE_DIR = Path(
    os.getenv("KG_QCR3_CACHE_DIR", str(ROOT / "runtime" / "cache" / "qcr3"))
).expanduser().resolve()
QCR3_FUSION_TOP_K = max(10, int(os.getenv("KG_QCR3_FUSION_TOP_K", "100")))
QCR3_POOL_SIZE = max(1, int(os.getenv("KG_QCR3_POOL_SIZE", "10")))
QCR3_CE_BATCH_SIZE = max(1, int(os.getenv("KG_QCR3_CE_BATCH_SIZE", "16")))
QCR3_CE_MAX_LENGTH = max(32, int(os.getenv("KG_QCR3_CE_MAX_LENGTH", "512")))
QCR3_WARMUP = _env_flag("KG_QCR3_WARMUP", True)

SESSION_COOKIE_NAME = os.getenv("WEB_SESSION_COOKIE", "sh_role_session").strip() or "sh_role_session"
SESSION_SECRET = os.getenv("WEB_SESSION_SECRET", "").strip() or secrets.token_hex(32)
SESSION_TTL_S = max(300, int(os.getenv("WEB_SESSION_TTL_S", "43200")))
COOKIE_SECURE = os.getenv("WEB_COOKIE_SECURE", "0").strip().lower() in {"1", "true", "yes", "on"}
KB_IMPORT_RATE_LIMIT = max(0, int(os.getenv("WEB_KB_IMPORT_RATE_LIMIT", "20")))
KB_IMPORT_RATE_WINDOW_S = max(1, int(os.getenv("WEB_KB_IMPORT_RATE_WINDOW_SECONDS", "60")))
KB_IMPORT_LIMITER = SlidingWindowLimiter(
    limit=KB_IMPORT_RATE_LIMIT,
    window_seconds=KB_IMPORT_RATE_WINDOW_S,
)
KB_WRITE_ALLOWED_ORIGINS = {
    value.strip().rstrip("/")
    for value in os.getenv("WEB_WRITE_ALLOWED_ORIGINS", "").split(",")
    if value.strip()
}

ROLE_LABELS = {
    "user": "游客",
    "admin": "管理员",
    "superadmin": "超级管理员",
}
ROLE_CAPABILITIES: Dict[str, List[str]] = {
    "user": [
        "assistant:use",
        "citation:read",
        "graph:read",
        "case:own",
    ],
    "admin": [
        "assistant:use",
        "citation:read",
        "graph:read",
        "graph:admin",
        "graph:export",
        "case:own",
        "kb:read",
        "admin:overview",
    ],
    "superadmin": [
        "assistant:use",
        "citation:read",
        "graph:read",
        "graph:admin",
        "graph:export",
        "case:own",
        "kb:read",
        "kb:write",
        "kb:delete",
        "task:manage",
        "quality:manage",
        "evidence:review",
        "admin:overview",
    ],
}

MODE_CONFIG: Dict[str, Dict[str, Any]] = {
    "r13": {
        "label": "R13 证据检索",
        "description": "Direct Evidence + Section 层级向量检索",
        "views": [VIEW_VECTOR],
        "final_top_k": 10,
        "view_top_k": 20,
        "enable_sub_questions": False,
    },
}

PIPELINE_LOCK = threading.Lock()
PIPELINES: Dict[str, AgenticRetrievalPipeline] = {}
PLAN_CACHE: Dict[str, Dict[str, Any]] = {}
PLAN_CACHE_LOCK = threading.Lock()
PLAN_CACHE_LOADED = False
RUNTIME_PLAN_CACHE_TTL_S = max(0.0, float(os.getenv("WEB_PLAN_CACHE_TTL_S", "1800")))
RUNTIME_PLAN_CACHE_MAX_ENTRIES = max(
    1, int(os.getenv("WEB_PLAN_CACHE_MAX_ENTRIES", "512"))
)
RUNTIME_PLAN_CACHE: OrderedDict[str, Dict[str, Any]] = OrderedDict()
RUNTIME_PLAN_CACHE_LOCK = threading.Lock()
RETRIEVAL_CACHE_TTL_S = max(0.0, float(os.getenv("WEB_RETRIEVAL_CACHE_TTL_S", "1800")))
RETRIEVAL_CACHE_MAX_ENTRIES = max(1, int(os.getenv("WEB_RETRIEVAL_CACHE_MAX_ENTRIES", "256")))
RETRIEVAL_CACHE_VERSION = os.getenv("WEB_RETRIEVAL_CACHE_VERSION", "retrieval-v2-qcr3").strip() or "retrieval-v2-qcr3"
RETRIEVAL_CACHE: OrderedDict[str, Dict[str, Any]] = OrderedDict()
RETRIEVAL_CACHE_LOCK = threading.Lock()
RETRIEVAL_CACHE_STATS = {"hits": 0, "misses": 0, "stores": 0, "evictions": 0}
ANSWER_CACHE_TTL_S = max(0.0, float(os.getenv("WEB_ANSWER_CACHE_TTL_S", "43200")))
ANSWER_CACHE_MAX_ENTRIES = max(1, int(os.getenv("WEB_ANSWER_CACHE_MAX_ENTRIES", "256")))
ANSWER_CACHE_VERSION = os.getenv("WEB_ANSWER_CACHE_VERSION", "answer-v4-qcr3").strip() or "answer-v4-qcr3"
ANSWER_CACHE: OrderedDict[str, Dict[str, Any]] = OrderedDict()
ANSWER_CACHE_LOCK = threading.Lock()
ANSWER_CACHE_STATS = {"hits": 0, "misses": 0, "stores": 0, "evictions": 0}
WEATHER_SERVICE = None
WEATHER_SERVICE_LOCK = threading.Lock()
WEATHER_SERVICE_ATTEMPTED = False
QCR3_RERANKER = None
QCR3_RERANKER_LOCK = threading.Lock()
QCR3_WARMUP_ERROR = ""
DOC_TITLES: Dict[str, str] | None = None
DOC_AUTHORS: Dict[str, str] | None = None
DOC_METADATA_PATH: Path | None = None
DOC_TITLES_LOCK = threading.Lock()
EVIDENCE_PAGES: Dict[str, Dict[str, Any]] | None = None
EVIDENCE_PAGES_LOCK = threading.Lock()

EXAMPLES = [
    {
        "qa_id": "qa_000001",
        "tag": "条件型",
        "question": "玉米南方锈病在空气温度和相对湿度达到什么条件时发病程度最为严重？",
    },
    {
        "qa_id": "qa_000009",
        "tag": "多证据",
        "question": "玉米南方锈病在种植密度过大、强降雨后以及大水漫灌条件下为什么会加重或蔓延？",
    },
    {
        "qa_id": "qa_000140",
        "tag": "地点 + 年份",
        "question": "2023年台风“杜苏芮”掠过河南后，对中抗和高感玉米品种进行南方锈病化学防治时选用了哪种药剂？",
    },
    {
        "qa_id": "qa_000133",
        "tag": "生育期",
        "question": "在南方锈病正常发生的年份，Faske and Emerson 发现抽雄期施药与乳熟期、蜡熟期施药相比防病增产效果如何？如果南方锈病发病较晚，又该选择哪个时期施药？",
    },
    {
        "qa_id": "qa_001274",
        "tag": "剂量",
        "question": "在祖丽皮耶·安外尔等的研究中，采用430 g/L戊唑醇SC 375 mL/hm2分次施药，完成第二次施药后14 d的防效是多少？该整体防效与高剂量戊唑醇处理相比表现如何？",
    },
]

DEMO_QUESTIONS = [
    {
        "qa_id": "demo_chain_00",
        "tag": "澄清追问",
        "question": "我地里玉米叶子上有些黄橙色的粉，是不是南方锈病？",
    },
    {
        "qa_id": "demo_chain_01",
        "tag": "症状判断",
        "question": "河南原阳，玉米正抽穗，这两天下雨多，叶子上有些黄橙色的粉",
    },
    {
        "qa_id": "demo_chain_02",
        "tag": "防治决策",
        "question": "现在病斑还不算多，这种情况需要马上防治吗，还是再观察几天？",
    },
    {
        "qa_id": "demo_chain_03",
        "tag": "巡田作业",
        "question": "如果要防治，接下来几天我该怎么安排巡田和打药？",
    },
]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=4000)
    mode: str = Field(default="r13", pattern="^r13$")
    top_k: int = Field(default=10, ge=1, le=20)
    use_llm_planner: bool = True
    use_llm_auditor: bool = False
    use_llm_synthesizer: bool = True
    replay_plan: bool = True
    include_raw: bool = False
    session_context: Dict[str, Any] = Field(default_factory=dict)


class RoleRequest(BaseModel):
    role: str = Field(..., pattern="^(user|admin|superadmin)$")
    access_code: Optional[str] = Field(default=None, max_length=512)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=1, max_length=256)
    role: Optional[str] = Field(default=None, pattern="^(user|admin|superadmin)$")


class ExperienceLoginRequest(BaseModel):
    role: str = Field(..., pattern="^(user|admin|superadmin)$")


class ImportLeaseRequest(BaseModel):
    worker_id: str = Field(..., min_length=1, max_length=160)
    lease_token: str = Field(..., min_length=1, max_length=160)


class EvidenceDraftRequest(BaseModel):
    chunk_uid: str = Field(..., min_length=1, max_length=160)
    keypoint_uid: str = Field(..., min_length=1, max_length=160)
    text: str = Field(..., min_length=1, max_length=20000)
    keypoint_summary: str = Field(default="", max_length=5000)
    event_type_name: str = Field(default="其他", max_length=120)
    pdf_page_start: int = Field(..., ge=1, le=100000)
    pdf_page_end: int = Field(..., ge=1, le=100000)


class FactDraftRequest(BaseModel):
    s: str = Field(..., min_length=1, max_length=500)
    p: str = Field(..., min_length=1, max_length=500)
    o: str = Field(..., min_length=1, max_length=500)
    qualifiers: Dict[str, str] = Field(default_factory=dict)
    source_evidence_uids: List[str] = Field(..., min_length=1, max_length=50)


class RiskReviewRequest(BaseModel):
    finding_ids: List[str] = Field(default_factory=list, max_length=50)
    finding_id: str = Field(default="", max_length=80)
    status: str = Field(..., pattern="^(pending|confirmed|false_positive|deferred|resolved)$")
    note: str = Field(default="", max_length=2000)


class CancelOpenRiskRequest(BaseModel):
    status: str = Field(default="false_positive", pattern="^(false_positive|resolved)$")
    note: str = Field(default="", max_length=2000)


class FactReviewDecisionRequest(BaseModel):
    candidate_ids: List[str] = Field(..., min_length=1, max_length=500)
    action: str = Field(..., min_length=1, max_length=20)
    note: str = Field(default="", max_length=2000)
    edited_fact: Optional[Dict[str, Any]] = None
    target_fact_id: Optional[int] = Field(default=None, ge=1)


class NormalizationReviewDecisionRequest(BaseModel):
    candidate_ids: List[str] = Field(..., min_length=1, max_length=500)
    action: str = Field(..., min_length=1, max_length=20)
    note: str = Field(default="", max_length=2000)
    edited_canonical: str = Field(default="", max_length=500)


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _b64decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _sign_session_payload(payload: bytes) -> str:
    digest = hmac.new(
        SESSION_SECRET.encode("utf-8"),
        payload,
        sha256,
    ).digest()
    return _b64encode(digest)


def _create_role_token(
    role: str,
    username: Optional[str] = None,
    display_name: Optional[str] = None,
) -> str:
    issued_at = int(time.time())
    token_data: Dict[str, Any] = {
        "role": role,
        "iat": issued_at,
        "exp": issued_at + SESSION_TTL_S,
        "nonce": secrets.token_urlsafe(8),
    }
    if username:
        token_data["username"] = username
    if display_name:
        token_data["display_name"] = display_name
    payload = json.dumps(
        token_data,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return f"{_b64encode(payload)}.{_sign_session_payload(payload)}"


def _read_role_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    if not token or "." not in token:
        return None
    encoded_payload, supplied_signature = token.split(".", 1)
    try:
        payload_bytes = _b64decode(encoded_payload)
        expected_signature = _sign_session_payload(payload_bytes)
        if not hmac.compare_digest(supplied_signature, expected_signature):
            return None
        payload = json.loads(payload_bytes.decode("utf-8"))
        role = str(payload.get("role") or "")
        expires_at = int(payload.get("exp") or 0)
        if role not in ROLE_LABELS or expires_at <= int(time.time()):
            return None
        payload["role"] = role
        payload["username"] = str(payload.get("username") or "") or None
        payload["display_name"] = str(payload.get("display_name") or "") or None
        payload["authenticated"] = False
        return payload
    except Exception:
        return None


def _current_role_session(request: Request) -> Dict[str, Any]:
    payload = _read_role_token(request.cookies.get(SESSION_COOKIE_NAME))
    if payload:
        username = payload.get("username")
        account = get_public_account(username) if username else None
        if account and account.get("role") == payload.get("role"):
            payload["display_name"] = payload.get("display_name") or account.get("display_name")
            payload["authenticated"] = True
            return payload
    return {
        "role": "user",
        "username": None,
        "display_name": None,
        "authenticated": False,
        "exp": None,
    }


def _public_role_session(session: Dict[str, Any]) -> Dict[str, Any]:
    role = str(session.get("role") or "user")
    username = str(session.get("username") or "") or None
    account_authenticated = bool(session.get("authenticated")) and bool(username)
    return {
        "role": role,
        "role_label": ROLE_LABELS.get(role, ROLE_LABELS["user"]),
        "capabilities": list(ROLE_CAPABILITIES.get(role, ROLE_CAPABILITIES["user"])),
        "authenticated": account_authenticated,
        "username": username,
        "display_name": str(session.get("display_name") or "") or None,
        "expires_at": session.get("exp"),
        "admin_access_code_required": False,
        "demo_role_switch": False,
    }


def _set_role_cookie(
    response: Response,
    role: str,
    username: Optional[str] = None,
    display_name: Optional[str] = None,
) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=_create_role_token(role, username=username, display_name=display_name),
        max_age=SESSION_TTL_S,
        path="/",
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
    )


def require_admin(request: Request) -> Dict[str, Any]:
    session = _current_role_session(request)
    if not session.get("authenticated") or session.get("role") not in {"admin", "superadmin"}:
        raise HTTPException(status_code=403, detail="需要系统管理员权限")
    return session


def require_super_admin(request: Request) -> Dict[str, Any]:
    session = _current_role_session(request)
    if not session.get("authenticated") or session.get("role") != "superadmin":
        raise HTTPException(status_code=403, detail="当前账户为只读权限，没有数据修改权限")
    return session


def _is_admin_request(request: Request) -> bool:
    session = _current_role_session(request)
    return bool(session.get("authenticated") and session.get("role") in {"admin", "superadmin"})


def _warm_runtime_stores(dataset_dir: str | Path) -> Dict[str, Any]:
    dataset = Path(dataset_dir).expanduser().resolve()
    kb_store = KnowledgeBaseStore(dataset)
    kb_summary = kb_store.summary()
    graph_store = KnowledgeGraphStore(dataset)
    graph_summary = graph_store.summary()
    return {
        "kb_store": kb_store,
        "graph_store": graph_store,
        "kb_summary": kb_summary,
        "graph_summary": graph_summary,
    }


def _make_runtime_snapshot(active: Dict[str, Any], stores: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "version": str(active.get("version") or ""),
        "dataset_dir": str(active.get("dataset_dir") or ""),
        "active": dict(active),
        "kb_store": stores["kb_store"],
        "graph_store": stores["graph_store"],
        "kb_summary": stores.get("kb_summary") or {},
        "graph_summary": stores.get("graph_summary") or {},
    }


def _install_runtime_snapshot(snapshot: Dict[str, Any]) -> None:
    global RUNTIME_DATA
    with RUNTIME_DATA_LOCK:
        RUNTIME_DATA = snapshot
    _invalidate_runtime_caches()


def _invalidate_runtime_caches() -> None:
    global DOC_TITLES, DOC_AUTHORS, DOC_METADATA_PATH, EVIDENCE_PAGES
    with DOC_TITLES_LOCK:
        DOC_TITLES = None
        DOC_AUTHORS = None
        DOC_METADATA_PATH = None
    with EVIDENCE_PAGES_LOCK:
        EVIDENCE_PAGES = None
    with RETRIEVAL_CACHE_LOCK:
        RETRIEVAL_CACHE.clear()
        for key in RETRIEVAL_CACHE_STATS:
            RETRIEVAL_CACHE_STATS[key] = 0
    with ANSWER_CACHE_LOCK:
        ANSWER_CACHE.clear()
        for key in ANSWER_CACHE_STATS:
            ANSWER_CACHE_STATS[key] = 0


def _runtime_data() -> Dict[str, Any]:
    """Return a fully warmed snapshot for the currently active publication."""
    global RUNTIME_DATA
    try:
        active = KB_PUBLICATION.active()
    except PublicationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    snapshot = RUNTIME_DATA
    if snapshot is not None and snapshot.get("version") == active.get("version"):
        return snapshot
    with RUNTIME_DATA_LOCK:
        snapshot = RUNTIME_DATA
        if snapshot is not None and snapshot.get("version") == active.get("version"):
            return snapshot
        for _attempt in range(2):
            active = KB_PUBLICATION.active()
            try:
                stores = _warm_runtime_stores(active["dataset_dir"])
            except (KnowledgeBaseUnavailable, GraphUnavailable) as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            latest = KB_PUBLICATION.active()
            if latest.get("version") != active.get("version"):
                continue
            snapshot = _make_runtime_snapshot(active, stores)
            RUNTIME_DATA = snapshot
            return snapshot
        raise HTTPException(status_code=503, detail="活动数据版本在索引构建期间发生变化，请重试")


def _registry_rows_by_id() -> Dict[int, Dict[str, Any]]:
    return {
        int(row["doc_id"]): row
        for row in KB_INGESTION.snapshot()
        if row.get("doc_id") is not None
    }


def _assert_registry_ready_for_release(target_doc_ids: List[int]) -> None:
    target = {int(value) for value in target_doc_ids}
    rows = _registry_rows_by_id()
    missing = sorted(target - set(rows))
    if missing:
        raise PublicationError(f"发布包含未登记文献：{missing[:20]}")
    processing = sorted(
        doc_id for doc_id in target if rows[doc_id].get("status") == "processing"
    )
    if processing:
        raise PublicationError(f"目标文献仍在构建中，不能发布：{processing[:20]}")


def _load_plan_cache() -> None:
    global PLAN_CACHE_LOADED
    if PLAN_CACHE_LOADED:
        return
    with PLAN_CACHE_LOCK:
        if PLAN_CACHE_LOADED:
            return
        for directory in (PLAN_DIR, DEMO_PLAN_DIR):
            if not directory.is_dir():
                continue
            for path in directory.glob("*.json"):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    question = str(payload.get("question") or "").strip()
                    plan = payload.get("plan")
                    if question and isinstance(plan, dict):
                        PLAN_CACHE[question] = plan
                except Exception:
                    continue
        PLAN_CACHE_LOADED = True


def _runtime_plan_cache_get(key: str) -> Optional[Dict[str, Any]]:
    if RUNTIME_PLAN_CACHE_TTL_S <= 0:
        return None
    now = time.monotonic()
    with RUNTIME_PLAN_CACHE_LOCK:
        entry = RUNTIME_PLAN_CACHE.get(key)
        if entry is None:
            return None
        if now - float(entry.get("created_at") or 0.0) > RUNTIME_PLAN_CACHE_TTL_S:
            RUNTIME_PLAN_CACHE.pop(key, None)
            return None
        RUNTIME_PLAN_CACHE.move_to_end(key)
        return deepcopy(entry.get("plan") or {})


def _runtime_plan_cache_store(key: str, plan: Dict[str, Any]) -> None:
    if RUNTIME_PLAN_CACHE_TTL_S <= 0 or not plan:
        return
    with RUNTIME_PLAN_CACHE_LOCK:
        RUNTIME_PLAN_CACHE[key] = {
            "created_at": time.monotonic(),
            "plan": deepcopy(plan),
        }
        RUNTIME_PLAN_CACHE.move_to_end(key)
        while len(RUNTIME_PLAN_CACHE) > RUNTIME_PLAN_CACHE_MAX_ENTRIES:
            RUNTIME_PLAN_CACHE.popitem(last=False)


_RETRIEVAL_CONTEXT_FIELDS = (
    "location",
    "region",
    "city",
    "crop",
    "disease",
    "growth_stage",
    "stage",
    "time",
    "symptom",
    "pending_question",
    "last_question",
    "environment_date",
    "environment_temperature_c",
    "environment_humidity_pct",
    "environment_precipitation_mm",
    "environment_wind_speed_ms",
    "environment_note",
)


def _retrieval_cache_key(
    question: str,
    *,
    mode: str,
    top_k: int,
    use_llm_auditor: bool,
    session_context: Optional[Dict[str, Any]] = None,
    plan: Optional[Dict[str, Any]] = None,
) -> str:
    context = session_context or {}
    context_fingerprint = {
        field: " ".join(str(context.get(field) or "").split())
        for field in _RETRIEVAL_CONTEXT_FIELDS
        if context.get(field) not in (None, "")
    }
    payload = {
        "version": RETRIEVAL_CACHE_VERSION,
        "question": " ".join(str(question or "").split()),
        "session_context": context_fingerprint,
        "mode": mode,
        "top_k": int(top_k),
        "use_llm_auditor": bool(use_llm_auditor),
        "plan": plan or {},
        "qcr3": {
            "enabled": QCR3_ENABLED,
            "fusion_top_k": QCR3_FUSION_TOP_K,
            "pool_size": QCR3_POOL_SIZE,
        },
        "collection": os.getenv("KG_MILVUS_COLLECTION", cfg.MILVUS_COLLECTION_NAME),
        "neo4j_uri": os.getenv("KG_NEO4J_URI", cfg.NEO4J_URI),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return sha256(raw.encode("utf-8")).hexdigest()


def _retrieval_cache_get(key: str) -> Optional[Dict[str, Any]]:
    if RETRIEVAL_CACHE_TTL_S <= 0:
        with RETRIEVAL_CACHE_LOCK:
            RETRIEVAL_CACHE_STATS["misses"] += 1
        return None
    now = time.monotonic()
    with RETRIEVAL_CACHE_LOCK:
        entry = RETRIEVAL_CACHE.get(key)
        if entry is None:
            RETRIEVAL_CACHE_STATS["misses"] += 1
            return None
        if now - float(entry.get("created_at") or 0.0) > RETRIEVAL_CACHE_TTL_S:
            RETRIEVAL_CACHE.pop(key, None)
            RETRIEVAL_CACHE_STATS["misses"] += 1
            return None
        RETRIEVAL_CACHE.move_to_end(key)
        RETRIEVAL_CACHE_STATS["hits"] += 1
        return entry.get("payload")


def _retrieval_cache_store(key: str, state: Dict[str, Any]) -> None:
    fused = state.get("fused_results") or []
    if RETRIEVAL_CACHE_TTL_S <= 0 or not fused:
        return
    payload = {
        "fused_results": fused,
        "audit": state.get("audit") or {},
        "sub_question_plans": state.get("sub_question_plans") or [],
        "view_counts": _view_counts(state),
        "secondary_done": bool(state.get("secondary_done")),
    }
    with RETRIEVAL_CACHE_LOCK:
        RETRIEVAL_CACHE[key] = {"created_at": time.monotonic(), "payload": payload}
        RETRIEVAL_CACHE.move_to_end(key)
        RETRIEVAL_CACHE_STATS["stores"] += 1
        while len(RETRIEVAL_CACHE) > RETRIEVAL_CACHE_MAX_ENTRIES:
            RETRIEVAL_CACHE.popitem(last=False)
            RETRIEVAL_CACHE_STATS["evictions"] += 1


def _answer_cache_key(
    question: str,
    *,
    mode: str,
    top_k: int,
    use_llm_auditor: bool,
    session_context: Optional[Dict[str, Any]] = None,
    plan: Optional[Dict[str, Any]] = None,
) -> str:
    retrieval_key = _retrieval_cache_key(
        question,
        mode=mode,
        top_k=top_k,
        use_llm_auditor=use_llm_auditor,
        session_context=session_context,
        plan=plan,
    )
    payload = {
        "version": ANSWER_CACHE_VERSION,
        "retrieval_key": retrieval_key,
        "model": cfg.KG_MODEL,
        "weather_mode": WEATHER_MODE,
        "weather_scenario_date": WEATHER_SCENARIO_DATE,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return sha256(raw.encode("utf-8")).hexdigest()


def _answer_cache_get(
    key: str,
    *,
    allow_live_weather: bool = False,
) -> Optional[Dict[str, Any]]:
    if ANSWER_CACHE_TTL_S <= 0:
        with ANSWER_CACHE_LOCK:
            ANSWER_CACHE_STATS["misses"] += 1
        return None
    now = time.monotonic()
    with ANSWER_CACHE_LOCK:
        entry = ANSWER_CACHE.get(key)
        if entry is None:
            ANSWER_CACHE_STATS["misses"] += 1
            return None
        if now - float(entry.get("created_at") or 0.0) > ANSWER_CACHE_TTL_S:
            ANSWER_CACHE.pop(key, None)
            ANSWER_CACHE_STATS["misses"] += 1
            return None
        if entry.get("weather_dependent") and not allow_live_weather:
            ANSWER_CACHE_STATS["misses"] += 1
            return None
        ANSWER_CACHE.move_to_end(key)
        ANSWER_CACHE_STATS["hits"] += 1
        return entry.get("answer")


def _answer_cache_store(
    key: str,
    answer: Dict[str, Any],
    *,
    weather_dependent: bool = False,
) -> None:
    if ANSWER_CACHE_TTL_S <= 0 or not answer:
        return
    with ANSWER_CACHE_LOCK:
        ANSWER_CACHE[key] = {
            "created_at": time.monotonic(),
            "weather_dependent": bool(weather_dependent),
            "answer": deepcopy(answer),
        }
        ANSWER_CACHE.move_to_end(key)
        ANSWER_CACHE_STATS["stores"] += 1
        while len(ANSWER_CACHE) > ANSWER_CACHE_MAX_ENTRIES:
            ANSWER_CACHE.popitem(last=False)
            ANSWER_CACHE_STATS["evictions"] += 1


def _get_weather_service():
    """Lazily build the existing QWeather-backed service.

    Missing weather configuration must not prevent the retrieval demo from
    starting; weather-aware questions then simply run without live weather.
    """
    global WEATHER_SERVICE, WEATHER_SERVICE_ATTEMPTED
    if WEATHER_SERVICE_ATTEMPTED:
        return WEATHER_SERVICE
    with WEATHER_SERVICE_LOCK:
        if WEATHER_SERVICE_ATTEMPTED:
            return WEATHER_SERVICE
        WEATHER_SERVICE_ATTEMPTED = True
        try:
            WEATHER_SERVICE = build_weather_service_from_env()
        except Exception as exc:
            WEATHER_SERVICE = None
            print(f"[WEBAPP][WEATHER] disabled: {exc}", flush=True)
    return WEATHER_SERVICE


def _looks_weather_related(question: str) -> bool:
    """Only bypass a frozen plan for explicit live-weather questions.

    Generic knowledge questions such as "20°C、相对湿度90%时发病最严重吗"
    contain 温度/湿度 but should keep using their frozen planner plan.
    """
    text = str(question or "")
    markers = (
        "现在天气", "当前天气", "实时天气", "天气怎么样", "天气如何",
        "天气预报", "未来两天", "未来三天", "未来几天", "未来一周",
        "近三天", "近期天气", "明天", "后天", "会下雨", "有降雨", "降雨吗",
        "适合防治", "防治窗口", "能否施药", "可以施药", "适合施药",
        "适合打药", "能否打药", "可以打药", "田间作业", "农事作业",
        "气温多少", "湿度多少",
    )
    if any(word in text for word in markers):
        return True
    try:
        inferred = normalize_weather_request(
            None,
            question=text,
            current_date=today_shanghai(),
        )
        return bool(inferred.get("needed"))
    except Exception:
        return False


def _merge_session_context(question: str, context: Dict[str, Any]) -> str:
    if not context:
        return question
    pending = str(context.get("pending_question") or "").strip()
    labels = (
        ("地区", ("location", "region", "city")),
        ("作物", ("crop",)),
        ("病害", ("disease",)),
        ("生育期/时间", ("growth_stage", "stage", "time")),
        ("症状", ("symptom",)),
        ("手工环境日期", ("environment_date",)),
        ("手工环境温度(°C)", ("environment_temperature_c",)),
        ("手工环境相对湿度(%)", ("environment_humidity_pct",)),
        ("手工环境降水(mm)", ("environment_precipitation_mm",)),
        ("手工环境风速(m/s)", ("environment_wind_speed_ms",)),
        ("手工环境备注", ("environment_note",)),
        ("天气", ("weather_summary", "weather")),
    )
    parts = []
    if pending:
        parts.append(f"待补充的上一轮问题：{pending}（本轮内容用于补充该问题，请合并理解）")
    else:
        labels += (("上一轮问题", ("last_question",)),)
    for label, keys in labels:
        value = ""
        for key in keys:
            candidate = context.get(key)
            if candidate:
                value = str(candidate).strip()
                break
        if value:
            parts.append(f"{label}：{value}")
    if not parts:
        return question
    return f"{question}\n\n【会话上下文】" + "；".join(parts)


def _active_dataset_dir() -> Path:
    try:
        return Path(KB_PUBLICATION.active()["dataset_dir"]).expanduser().resolve()
    except (PublicationError, KeyError, OSError):
        return KB_DATASET_DIR


def _qcr3_model_files() -> List[Path]:
    if not QCR3_MODEL_DIR.is_dir():
        return []
    return sorted(QCR3_MODEL_DIR.glob("seed_*.json"))


def _ce_model_available() -> bool:
    return (QCR3_CE_MODEL_PATH / "config.json").is_file()


def _qcr3_status() -> Dict[str, Any]:
    dataset_dir = _active_dataset_dir()
    model_files = _qcr3_model_files()
    ce_available = _ce_model_available()
    dataset_ready = (
        (dataset_dir / "04_chunks.jsonl").is_file()
        and (dataset_dir / "11_facts.jsonl").is_file()
    )
    payload: Dict[str, Any] = {
        "enabled": bool(QCR3_ENABLED),
        "ready": bool(
            QCR3_ENABLED
            and len(model_files) >= 5
            and ce_available
            and dataset_ready
        ),
        "model": "QCR-3",
        "features": ["r13_minmax", "ce_minmax", "f3_context"],
        "model_dir": str(QCR3_MODEL_DIR),
        "model_files": [path.name for path in model_files],
        "model_count": len(model_files),
        "ce_model_path": str(QCR3_CE_MODEL_PATH),
        "ce_model_present": ce_available,
        "dataset_dir": str(dataset_dir),
        "dataset_ready": dataset_ready,
        "fusion_top_k": QCR3_FUSION_TOP_K,
        "pool_size": QCR3_POOL_SIZE,
        "warmup_error": QCR3_WARMUP_ERROR or None,
    }
    reranker = QCR3_RERANKER
    if reranker is not None and hasattr(reranker, "status"):
        try:
            runtime_status = reranker.status()
            payload.update(
                {
                    "loaded": bool(runtime_status.get("loaded")),
                    "ce_loaded": bool(runtime_status.get("ce_loaded")),
                    "index_loaded": bool(runtime_status.get("index_loaded")),
                    "chunk_count": int(runtime_status.get("chunk_count") or 0),
                    "ce_load_error": runtime_status.get("ce_load_error") or None,
                }
            )
        except Exception as exc:
            payload["status_error"] = str(exc)[:300]
    else:
        payload.update(
            {
                "loaded": False,
                "ce_loaded": False,
                "index_loaded": False,
                "chunk_count": 0,
            }
        )
    return payload


def _get_qcr3_reranker(*, warmup: bool = False):
    global QCR3_RERANKER, QCR3_WARMUP_ERROR
    if not QCR3_ENABLED:
        return None
    with QCR3_RERANKER_LOCK:
        if QCR3_RERANKER is None:
            model_files = _qcr3_model_files()
            if len(model_files) < 5:
                print(
                    f"[WEBAPP][QCR3] disabled: 模型目录缺少 5 个 seed 模型：{QCR3_MODEL_DIR}",
                    flush=True,
                )
                return None
            if not _ce_model_available():
                print(
                    f"[WEBAPP][QCR3] disabled: CE 模型目录不可用：{QCR3_CE_MODEL_PATH}",
                    flush=True,
                )
                return None
            try:
                from online.agentic_retrieval.qcr3 import QCR3Reranker

                QCR3_RERANKER = QCR3Reranker(
                    dataset_dir_provider=_active_dataset_dir,
                    cache_dir=QCR3_CACHE_DIR,
                    model_dir=QCR3_MODEL_DIR,
                    ce_model_path=QCR3_CE_MODEL_PATH,
                    ce_batch_size=QCR3_CE_BATCH_SIZE,
                    ce_max_length=QCR3_CE_MAX_LENGTH,
                    pool_size=QCR3_POOL_SIZE,
                )
            except Exception as exc:
                QCR3_WARMUP_ERROR = str(exc)[:500]
                print(f"[WEBAPP][QCR3] init failed: {exc}", flush=True)
                return None
        reranker = QCR3_RERANKER
    if warmup and reranker is not None:
        try:
            reranker.warmup()
            QCR3_WARMUP_ERROR = ""
            print("[WEBAPP][QCR3] warmup complete", flush=True)
        except Exception as exc:
            QCR3_WARMUP_ERROR = str(exc)[:500]
            print(f"[WEBAPP][QCR3] warmup failed: {exc}", flush=True)
    return reranker


def _find_document_id_by_title(title: str) -> Optional[int]:
    needle = _search_text(title).replace(" ", "")
    if not needle:
        return None
    runtime = _runtime_data()
    for row in runtime["kb_store"].document_rows():
        if needle in {
            _search_text(row.get("title")).replace(" ", ""),
            _search_text(row.get("source_name")).replace(" ", ""),
        }:
            return int(row["doc_id"])
    return None


def _resolve_document_pdf(
    doc_id: int, *, title: str = ""
) -> tuple[Dict[str, Any], Optional[Path]]:
    runtime = _runtime_data()
    try:
        document = runtime["kb_store"].get_document(doc_id, preview_limit=1)
    except KeyError:
        replacement_id = _find_document_id_by_title(title)
        if replacement_id is None:
            raise
        document = runtime["kb_store"].get_document(replacement_id, preview_limit=1)
    else:
        if title and _search_text(title) not in {
            _search_text(document.get("title")),
            _search_text(document.get("source_name")),
        }:
            replacement_id = _find_document_id_by_title(title)
            if replacement_id is not None:
                document = runtime["kb_store"].get_document(replacement_id, preview_limit=1)
    source_name = Path(str(document.get("source_name") or "")).name
    candidates: List[Path] = []
    try:
        job = KB_INGESTION.get_job(doc_id).get("document") or {}
        for value in (job.get("staged_path"), job.get("source_path")):
            text = str(value or "").strip()
            if text:
                candidates.append(Path(text).expanduser())
    except Exception:
        pass
    if source_name:
        dataset_dir = Path(
            runtime.get("dataset_dir") or runtime["kb_store"].dataset_dir
        ).expanduser().resolve()
        for base in [dataset_dir, *dataset_dir.parents[:3], KB_DATASET_DIR.parent]:
            for folder in ("00_pdf_unique", "pdfs", ""):
                candidates.append((base / folder / source_name) if folder else (base / source_name))
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        try:
            path = candidate.resolve()
        except OSError:
            continue
        if path.is_file() and path.suffix.lower() == ".pdf":
            return document, path
    return document, None


def _pdf_page_count(path: Optional[Path]) -> int:
    if path is None:
        return 0
    try:
        import fitz

        with fitz.open(str(path)) as document:
            return max(0, int(document.page_count))
    except Exception as exc:
        print(f"[WEBAPP][PDF] failed to read page count for {path}: {exc}", flush=True)
        return 0


def _document_metadata_candidates() -> List[Path]:
    candidates = [DOCS_PATH, _active_dataset_dir() / "01_documents.json", KB_DATASET_DIR / "01_documents.json"]
    unique: List[Path] = []
    seen = set()
    for path in candidates:
        key = str(path.expanduser().resolve()) if path else ""
        if key and key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _document_metadata_path() -> Path | None:
    for path in _document_metadata_candidates():
        if path.is_file():
            return path
    return None


def _evidence_page_candidates() -> List[Path]:
    active = _active_dataset_dir()
    candidates = [
        EVIDENCE_PAGE_MAP_PATH,
        active / "evidence_page_map.jsonl",
        EVIDENCE_PATH,
        active / "06_evidence.jsonl",
        KB_DATASET_DIR / "evidence_page_map.jsonl",
        KB_DATASET_DIR / "06_evidence.jsonl",
    ]
    unique: List[Path] = []
    seen = set()
    for path in candidates:
        key = str(path.expanduser().resolve()) if path else ""
        if key and key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _doc_titles() -> Dict[str, str]:
    global DOC_TITLES, DOC_AUTHORS, DOC_METADATA_PATH
    if DOC_TITLES is not None:
        return DOC_TITLES
    with DOC_TITLES_LOCK:
        if DOC_TITLES is not None:
            return DOC_TITLES
        mapping: Dict[str, str] = {}
        authors: Dict[str, str] = {}
        try:
            metadata_path = _document_metadata_path()
            if metadata_path is None:
                raise FileNotFoundError("未找到活动文献登记 01_documents.json")
            rows = json.loads(metadata_path.read_text(encoding="utf-8"))
            if isinstance(rows, list):
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    doc_id = row.get("doc_id")
                    title = str(row.get("doc_title") or "").strip()
                    source_name = str(row.get("source_name") or "").strip()
                    if not title or "发明名称" in title:
                        title = source_name
                    source_parts = [part.strip() for part in source_name.split("_") if part.strip()]
                    author = source_parts[-1] if len(source_parts) > 1 else ""
                    if author == "专利" and len(source_parts) > 1:
                        author = source_parts[-2]
                    if author:
                        for suffix in (f"_{author}_专利", f"_{author}", "_专利"):
                            if title.endswith(suffix):
                                title = title[:-len(suffix)]
                                break
                    if doc_id is not None and title:
                        mapping[str(doc_id)] = title
                    if doc_id is not None and author:
                        authors[str(doc_id)] = author
            DOC_METADATA_PATH = metadata_path
        except Exception as exc:
            print(f"[WEBAPP][DOCS] failed to load titles: {exc}", flush=True)
        DOC_TITLES = mapping
        DOC_AUTHORS = authors
    return DOC_TITLES


def _doc_authors() -> Dict[str, str]:
    _doc_titles()
    return DOC_AUTHORS or {}


def _evidence_pages() -> Dict[str, Dict[str, Any]]:
    global EVIDENCE_PAGES
    if EVIDENCE_PAGES is not None:
        return EVIDENCE_PAGES
    with EVIDENCE_PAGES_LOCK:
        if EVIDENCE_PAGES is not None:
            return EVIDENCE_PAGES
        mapping: Dict[str, Dict[str, Any]] = {}
        for path in _evidence_page_candidates():
            if not path.is_file():
                continue
            try:
                for raw_line in path.read_text(encoding="utf-8").splitlines():
                    if not raw_line.strip():
                        continue
                    row = json.loads(raw_line)
                    evidence_uid = str(row.get("evidence_uid") or "").strip()
                    if evidence_uid:
                        current = mapping.setdefault(evidence_uid, {})
                        current.update(
                            {
                                key: value
                                for key, value in row.items()
                                if value not in (None, "", [], {})
                            }
                        )
            except Exception as exc:
                print(f"[WEBAPP][PAGES] failed to load {path}: {exc}", flush=True)
        EVIDENCE_PAGES = mapping
        print(f"[WEBAPP][PAGES] loaded={len(mapping)}", flush=True)
    return EVIDENCE_PAGES


def _page_label(start: Any, end: Any) -> str:
    try:
        start_value = int(start)
        end_value = int(end)
    except (TypeError, ValueError):
        return ""
    if start_value <= 0 or end_value < start_value:
        return ""
    if start_value == end_value:
        return f"PDF 第 {start_value} 页"
    return f"PDF 第 {start_value}–{end_value} 页"


def _as_int_header(value: Any) -> int:
    try:
        return int(str(value or "0"))
    except (TypeError, ValueError):
        return 0


def _get_pipeline(mode: str) -> AgenticRetrievalPipeline:
    if mode not in MODE_CONFIG:
        raise HTTPException(status_code=400, detail=f"未知模式: {mode}")
    if mode in PIPELINES:
        return PIPELINES[mode]

    spec = MODE_CONFIG[mode]
    weather_service = _get_weather_service()
    reranker = _get_qcr3_reranker()
    fusion_top_k = (
        QCR3_FUSION_TOP_K
        if reranker is not None
        else int(spec["final_top_k"])
    )
    pipeline = AgenticRetrievalPipeline(
        milvus_uri=os.getenv("KG_MILVUS_URI", cfg.MILVUS_URI),
        collection_name=os.getenv("KG_MILVUS_COLLECTION", cfg.MILVUS_COLLECTION_NAME),
        model_path=os.getenv("KG_BGE_MODEL_PATH", DEFAULT_MODEL_PATH),
        metric_type="COSINE",
        use_llm_planner=True,
        use_llm_auditor=False,
        use_llm_synthesizer=True,
        fallback_rule_plan=True,
        vector_top_k=int(spec["view_top_k"]),
        entity_top_k=int(spec["view_top_k"]),
        relation_top_k=int(spec["view_top_k"]),
        path_top_k=int(spec["view_top_k"]),
        final_top_k=int(spec["final_top_k"]),
        candidate_limit=300,
        max_secondary_retrieval=0,
        enable_sub_questions=bool(spec["enable_sub_questions"]),
        max_sub_questions=3,
        sub_question_top_k=5,
        strict_views=False,
        enabled_views=list(spec["views"]),
        fusion_mode=cfg.FUSION_MODE,
        fusion_view_weights=cfg.FUSION_VIEW_WEIGHTS,
        fusion_rrf_k=cfg.FUSION_RRF_K,
        reranker=reranker,
        fusion_top_k=fusion_top_k,
        weather_service=weather_service,
        enable_weather_planning=weather_service is not None,
        current_date_override=(
            WEATHER_SCENARIO_DATE
            if WEATHER_MODE in {"replay", "historical_replay"}
            else None
        ),
        verbose=False,
    )
    PIPELINES[mode] = pipeline
    return pipeline


def _view_counts(state: Dict[str, Any]) -> Dict[str, int]:
    return {
        str(view): len(rows or [])
        for view, rows in (state.get("candidates_by_view") or {}).items()
    }


def _compact_evidence(item: Dict[str, Any], rank: int) -> Dict[str, Any]:
    def text(value: Any, limit: int = 1200) -> str:
        value = str(value or "").strip()
        return value if len(value) <= limit else value[: limit - 1] + "…"

    extra = item.get("extra") if isinstance(item.get("extra"), dict) else {}
    chunk_uids = [value for value in (item.get("chunk_uids") or []) if value]
    chunk_uid = item.get("chunk_uid") or (chunk_uids[0] if chunk_uids else None)
    doc_ids = list(item.get("doc_ids") or [])
    if item.get("doc_id") is not None and item.get("doc_id") not in doc_ids:
        doc_ids.append(item.get("doc_id"))
    titles = _doc_titles()
    authors = _doc_authors()
    doc_titles = []
    doc_authors = []
    for doc_id in doc_ids:
        title = titles.get(str(doc_id))
        if title and title not in doc_titles:
            doc_titles.append(title)
        author = authors.get(str(doc_id))
        if author and author not in doc_authors:
            doc_authors.append(author)
    page_row = _evidence_pages().get(str(item.get("evidence_uid") or "").strip(), {})
    page_start = page_row.get("pdf_page_start", item.get("pdf_page_start"))
    page_end = page_row.get("pdf_page_end", item.get("pdf_page_end"))
    pdf_pages = page_row.get("pdf_pages", item.get("pdf_pages") or [])
    page_exact = bool(page_row.get("pdf_page_exact", item.get("pdf_page_exact")))
    if page_start is not None and page_end is not None and page_start == page_end:
        page_exact = True
    return {
        "rank": rank,
        "evidence_uid": item.get("evidence_uid"),
        "chunk_uid": chunk_uid,
        "chunk_uids": chunk_uids,
        "doc_ids": doc_ids,
        "doc_titles": doc_titles,
        "doc_title": doc_titles[0] if doc_titles else "",
        "doc_authors": doc_authors,
        "doc_author": doc_authors[0] if doc_authors else "",
        "final_score": item.get("final_score"),
        "best_view_score": item.get("best_view_score"),
        "r13_rank": item.get("r13_rank"),
        "score_kind": item.get("score_kind") or "r13_fusion",
        "rerank": item.get("rerank"),
        "source_evidence_uids": list(
            item.get("source_evidence_uids")
            or item.get("collapsed_evidence_uids")
            or []
        ),
        "source_views": item.get("source_views") or [item.get("source_view")],
        "reasons": item.get("reasons") or [],
        "evidence_text": text(item.get("evidence_text")),
        "keypoint_summary": text(extra.get("keypoint_summary") or item.get("keypoint_summary")),
        "condition_score": extra.get("condition_score", item.get("condition_score")),
        "fact_score": extra.get("fact_score", item.get("fact_score")),
        "event_type_name": item.get("event_type_name"),
        "matched_fact_ids": item.get("matched_fact_ids") or [],
        "pdf_page_start": page_start,
        "pdf_page_end": page_end,
        "pdf_pages": list(pdf_pages or []),
        "pdf_page_exact": page_exact,
        "page_status": page_row.get("page_status", item.get("page_status", "")),
        "pdf_page_label": _page_label(page_start, page_end),
    }


def _public_weather(payload: Dict[str, Any] | None) -> Dict[str, Any] | None:
    if not payload:
        return None
    current = payload.get("current") or {}
    forecast = payload.get("forecast") or {}
    days = []
    for row in (forecast.get("days") or []):
        days.append({
            "date": row.get("date"),
            "condition_day": row.get("condition_day"),
            "condition_night": row.get("condition_night"),
            "temperature_max_c": row.get("temperature_max_c"),
            "temperature_min_c": row.get("temperature_min_c"),
            "temperature_avg_c": row.get("temperature_avg_c"),
            "humidity_pct": row.get("humidity_pct"),
            "precipitation_mm": row.get("precipitation_mm"),
            "precipitation_probability_pct": row.get("precipitation_probability_pct"),
            "wind_speed_ms": row.get("wind_speed_ms"),
            "wind_speed_max_ms": row.get("wind_speed_max_ms"),
        })
    return {
        "status": payload.get("status"),
        "summary_text": payload.get("summary_text") or "",
        "source": payload.get("source") or "",
        "mode": (payload.get("metadata") or {}).get("mode") or "live",
        "scenario_date": (payload.get("metadata") or {}).get("scenario_date"),
        "source_url": (payload.get("metadata") or {}).get("source_url"),
        "note": (payload.get("metadata") or {}).get("note"),
        "temporal_resolution": (payload.get("metadata") or {}).get(
            "temporal_resolution"
        ),
        "observation_time": payload.get("observation_time"),
        "location": payload.get("location") or {},
        "values": payload.get("values") or {},
        "current": current.get("values") or {},
        "forecast_days": days,
        "request": payload.get("request") or {},
        "missing": payload.get("missing") or [],
    }


def _public_result(state: Dict[str, Any], *, mode: str, elapsed: float, include_raw: bool) -> Dict[str, Any]:
    plan = state.get("plan") or {}
    answer = state.get("answer") or {}
    audit = state.get("audit") or {}
    fused = state.get("fused_results") or []
    evidence = [_compact_evidence(item, rank) for rank, item in enumerate(fused, start=1)]
    used = set(answer.get("used_evidence_uids") or [])
    for item in evidence:
        item["used_in_answer"] = item.get("evidence_uid") in used

    result: Dict[str, Any] = {
        "ok": True,
        "mode": mode,
        "mode_label": MODE_CONFIG[mode]["label"],
        "elapsed_seconds": round(elapsed, 3),
        "question": state.get("question") or plan.get("original_question") or "",
        "answer": {
            "text": answer.get("answer") or "当前没有生成答案。",
            "reasoning_summary": answer.get("reasoning_summary") or "",
            "used_evidence_uids": answer.get("used_evidence_uids") or [],
            "used_doc_ids": answer.get("used_doc_ids") or [],
            "confidence": answer.get("confidence"),
            "insufficient_evidence": answer.get("insufficient_evidence", False),
        },
        "plan": {
            "rewritten_question": plan.get("rewritten_question") or "",
            "intent": plan.get("intent") or "",
            "answer_type": plan.get("answer_type") or "",
            "need_clarification": plan.get("need_clarification", False),
            "clarifying_question": plan.get("clarifying_question") or "",
            "slot_profile": plan.get("slot_profile") or "",
            "slots": plan.get("slots") or {},
            "target_event_types": plan.get("target_event_types") or [],
            "relation_hints": plan.get("relation_hints") or [],
            "query_terms": plan.get("query_terms") or [],
            "sub_questions": plan.get("sub_questions") or [],
            "weather_request": plan.get("weather_request") or {},
        },
        "weather": _public_weather(state.get("weather")),
        "evidence": evidence,
        "view_counts": state.get("view_counts") or _view_counts(state),
        "audit": {
            "need_secondary_retrieval": audit.get("need_secondary_retrieval", False),
            "coverage": audit.get("coverage"),
            "conflict_count": audit.get("conflict_count"),
            "notes": audit.get("notes") or [],
            "labels": audit.get("labels") or [],
        },
        "llm_runtime": get_llm_runtime_status(),
    }
    if include_raw:
        result["raw_state"] = state
    return result


def _probe_neo4j() -> Dict[str, Any]:
    uri = os.getenv("KG_NEO4J_URI", cfg.NEO4J_URI)
    payload: Dict[str, Any] = {"ok": False, "uri": uri}
    try:
        from neo4j import GraphDatabase

        driver = GraphDatabase.driver(
            uri,
            auth=(
                os.getenv("KG_NEO4J_USER", cfg.NEO4J_USER),
                os.getenv("KG_NEO4J_PASSWORD", cfg.NEO4J_PASSWORD),
            ),
        )
        driver.verify_connectivity()
        driver.close()
        payload["ok"] = True
    except Exception as exc:
        payload["error"] = str(exc)[:300]
    return payload


def _probe_bge() -> Dict[str, Any]:
    payload: Dict[str, Any] = {"ok": False, "url": BGE_HEALTH_URL}
    try:
        import requests

        response = requests.get(BGE_HEALTH_URL, timeout=1.5)
        payload["ok"] = response.ok
        if response.ok:
            try:
                payload["detail"] = response.json()
            except ValueError:
                payload["detail"] = response.text[:300]
    except Exception as exc:
        payload["error"] = str(exc)[:300]
    return payload


def _probe_vector_store() -> Dict[str, Any]:
    uri = str(os.getenv("KG_MILVUS_URI", cfg.MILVUS_URI) or "").strip()
    payload: Dict[str, Any] = {
        "ok": False,
        "uri": uri,
        "status": STATUS_BLOCKED,
        "detail": "未配置向量库地址",
    }
    if not uri:
        return payload
    if uri.startswith(("http://", "https://")):
        payload.update(
            {
                "ok": True,
                "status": STATUS_CONFIGURED,
                "detail": "已配置远程 Milvus 地址；服务端未执行集合级连通性探测",
            }
        )
        return payload
    path = Path(uri.removeprefix("file://")).expanduser()
    exists = path.exists()
    payload.update(
        {
            "ok": exists,
            "status": STATUS_READY if exists else STATUS_BLOCKED,
            "detail": "本地向量库文件存在" if exists else "本地向量库文件不存在",
            "path": str(path),
        }
    )
    return payload


def _weather_health() -> Dict[str, Any]:
    configured = (
        WEATHER_MODE in {"replay", "historical_replay"}
        or bool(
            os.getenv("QWEATHER_API_HOST")
            and (
                os.getenv("QWEATHER_API_KEY")
                or os.getenv("QWEATHER_BEARER_TOKEN")
            )
        )
    )
    return {
        "ok": configured,
        "configured": configured,
        "mode": WEATHER_MODE,
        "scenario_date": WEATHER_SCENARIO_DATE or None,
        "scenario_label": WEATHER_SCENARIO_LABEL,
        "default_location": DEFAULT_WEATHER_LOCATION,
        "monthly_limit": int(os.getenv("WEATHER_MONTHLY_LIMIT", "45000")),
    }


def _snapshot_check(dataset_dir: Path, names: List[str]) -> Dict[str, Any]:
    missing = [name for name in names if not (dataset_dir / name).is_file()]
    return {
        "path": str(dataset_dir),
        "missing": missing,
        "ready": not missing,
    }


def _readiness_components(
    *,
    active: Dict[str, Any] | None,
    active_error: str,
    neo4j: Dict[str, Any],
    bge: Dict[str, Any],
    vector_store: Dict[str, Any],
    weather: Dict[str, Any],
    qcr3: Dict[str, Any],
) -> List[Dict[str, Any]]:
    dataset_dir = Path(active.get("dataset_dir") or KB_DATASET_DIR) if active else KB_DATASET_DIR
    version = str(active.get("version") or "") if active else ""
    snapshot = RUNTIME_DATA if RUNTIME_DATA and RUNTIME_DATA.get("version") == version else None

    kb_check = _snapshot_check(
        dataset_dir,
        ["01_documents.json", "03_structure.json", "04_chunks.jsonl", "05_keypoints.jsonl", "06_evidence.jsonl", "11_facts.jsonl"],
    )
    kb_status = STATUS_READY
    kb_detail = "活动知识库快照可读"
    if active_error:
        kb_status = STATUS_BLOCKED
        kb_detail = active_error
    elif not kb_check["ready"]:
        kb_status = STATUS_BLOCKED
        kb_detail = "缺少知识库文件：" + "、".join(kb_check["missing"])
    elif snapshot is None:
        kb_detail = "活动知识库文件完整；首次访问时建立进程内索引"
    else:
        kb_detail = "活动知识库快照已加载"

    graph_check = _snapshot_check(dataset_dir, ["01_documents.json", "06_evidence.jsonl", "11_facts.jsonl"])
    graph_status = STATUS_READY
    graph_detail = "活动图谱快照可读"
    if active_error:
        graph_status = STATUS_BLOCKED
        graph_detail = active_error
    elif not graph_check["ready"]:
        graph_status = STATUS_BLOCKED
        graph_detail = "缺少图谱文件：" + "、".join(graph_check["missing"])
    elif snapshot is None:
        graph_detail = "活动图谱文件完整；首次访问时建立进程内索引"
    else:
        graph_detail = "活动图谱快照已加载"

    kb_summary = (snapshot or {}).get("kb_summary") or {}
    graph_summary = (snapshot or {}).get("graph_summary") or {}
    kb_counts = kb_summary.get("counts") or {}
    backend_count = len(cfg.KG_LLM_BACKENDS)
    active_backend = get_llm_runtime_status().get("active_backend")
    llm_status = STATUS_READY if active_backend else (STATUS_CONFIGURED if backend_count else STATUS_BLOCKED)
    llm_detail = (
        f"已激活后端：{active_backend}"
        if active_backend
        else (f"已配置 {backend_count} 个后端，首次调用时选择" if backend_count else "未配置 LLM 后端")
    )

    qa_path = QA_PATH.expanduser()
    qa_ready = qa_path.is_file() and qa_path.stat().st_size > 0
    metadata_path = _document_metadata_path()
    try:
        manifest = KB_PUBLICATION.active_manifest()
        manifest_matches = KB_PUBLICATION.manifest_matches_active()
    except PublicationError:
        manifest = None
        manifest_matches = False
    manifest_required = bool(active and active.get("source") == "release")
    if manifest_matches:
        manifest_status = STATUS_READY
        manifest_detail = f"活动版本清单匹配，数据指纹 {str(manifest.get('dataset_fingerprint') or '')[:28]}…"
    elif manifest_required:
        manifest_status = STATUS_BLOCKED
        manifest_detail = "活动 release 缺少匹配的版本清单或数据指纹已变化"
    else:
        manifest_status = STATUS_DEGRADED
        manifest_detail = "当前基线尚未生成版本清单"
    weather_detail = (
        f"天气服务已配置，模式 {weather.get('mode')}"
        if weather.get("configured")
        else f"天气服务未配置，模式 {weather.get('mode')}"
    )
    if not qcr3.get("enabled"):
        qcr3_status = STATUS_CONFIGURED
        qcr3_detail = "QCR-3 已关闭，使用 R13 融合排序"
    elif qcr3.get("ready"):
        qcr3_status = STATUS_READY
        qcr3_detail = (
            f"QCR-3 已就绪：{qcr3.get('model_count', 0)} 个 seed 模型，"
            f"融合池 {qcr3.get('fusion_top_k')}，候选池 {qcr3.get('pool_size')}"
        )
    else:
        qcr3_status = STATUS_DEGRADED
        missing = []
        if int(qcr3.get("model_count") or 0) < 5:
            missing.append("seed 模型")
        if not qcr3.get("ce_model_present"):
            missing.append("CE 模型")
        if not qcr3.get("dataset_ready"):
            missing.append("Chunk/Fact 数据")
        qcr3_detail = "QCR-3 配置不完整：" + "、".join(missing or ["未知组件"])
    return [
        component(
            "web",
            "Web 服务",
            STATUS_READY,
            f"FastAPI 运行中，版本 {APP_VERSION}",
            version=APP_VERSION,
        ),
        component(
            "kb_snapshot",
            "知识库快照",
            kb_status,
            kb_detail,
            path=str(dataset_dir),
            release_id=(active or {}).get("active_release_id"),
            counts=kb_counts,
        ),
        component(
            "graph_snapshot",
            "图谱快照",
            graph_status,
            graph_detail,
            path=str(dataset_dir),
            documents=graph_summary.get("documents"),
            entities=graph_summary.get("entities"),
            facts=graph_summary.get("facts"),
        ),
        component(
            "release_manifest",
            "发布清单",
            manifest_status,
            manifest_detail,
            required=manifest_required,
            path=str(KB_PUBLICATION.active_manifest_path),
            dataset_fingerprint=(manifest or {}).get("dataset_fingerprint"),
            r13_config_id=((manifest or {}).get("runtime") or {}).get("r13_config_id"),
        ),
        component(
            "vector_store",
            "向量库",
            vector_store["status"],
            vector_store["detail"],
            uri=vector_store.get("uri"),
            path=vector_store.get("path"),
        ),
        component(
            "bge",
            "BGE 向量服务",
            STATUS_READY if bge.get("ok") else STATUS_BLOCKED,
            "健康检查通过" if bge.get("ok") else str(bge.get("error") or "服务不可达"),
            url=bge.get("url"),
        ),
        component(
            "qcr3",
            "QCR-3 证据重排",
            qcr3_status,
            qcr3_detail,
            required=False,
            enabled=bool(qcr3.get("enabled")),
            ready=bool(qcr3.get("ready")),
            model_count=qcr3.get("model_count", 0),
            features=qcr3.get("features") or [],
        ),
        component(
            "neo4j",
            "Neo4j",
            STATUS_READY if neo4j.get("ok") else STATUS_DEGRADED,
            "连接成功" if neo4j.get("ok") else str(neo4j.get("error") or "连接不可用"),
            required=False,
            uri=neo4j.get("uri"),
            detail_note="R13 与 Web 本地图谱不依赖 Neo4j 在线",
        ),
        component(
            "qa_data",
            "问答数据",
            STATUS_READY if qa_ready else STATUS_DEGRADED,
            "问答文件可读" if qa_ready else "问答文件未配置或为空；不影响在线检索，但影响评测接口",
            required=False,
            path=str(qa_path),
        ),
        component(
            "metadata",
            "文献元数据",
            STATUS_READY if metadata_path else STATUS_DEGRADED,
            f"使用 {metadata_path.name}" if metadata_path else "未找到文献登记文件",
            required=False,
            configured_path=str(DOCS_PATH),
            path=str(metadata_path) if metadata_path else None,
        ),
        component(
            "llm",
            "答案生成模型",
            llm_status,
            llm_detail,
            model=cfg.KG_MODEL,
            backends=backend_count,
            active_backend=active_backend,
        ),
        component(
            "weather",
            "天气服务",
            STATUS_CONFIGURED,
            weather_detail,
            required=False,
            enabled=bool(weather.get("configured")),
            mode=weather.get("mode"),
        ),
    ]


def _activation_manifest_context(stores: Dict[str, Any], dataset_dir: str | Path) -> Dict[str, Any]:
    kb_summary = stores.get("kb_summary") or {}
    graph_summary = stores.get("graph_summary") or {}
    return {
        "runtime": {
            "webapp_version": APP_VERSION,
            "r13_config_id": R13_CONFIG_ID,
            "r13_config": dict(R13_RETRIEVAL_ENV),
            "dataset_dir": str(Path(dataset_dir).expanduser().resolve()),
            "kb_snapshot": {
                "status": "ready",
                "counts": kb_summary.get("counts") or {},
                "indexed_at": (kb_summary.get("dataset") or {}).get("indexed_at"),
            },
            "graph_snapshot": {
                "status": "ready",
                "documents": graph_summary.get("documents"),
                "entities": graph_summary.get("entities"),
                "facts": graph_summary.get("facts"),
                "evidence": graph_summary.get("evidence"),
            },
        },
        "external_indices": {
            "milvus": {
                "status": "not_synced",
                "configured": bool(os.getenv("KG_MILVUS_URI", cfg.MILVUS_URI)),
                "uri": os.getenv("KG_MILVUS_URI", cfg.MILVUS_URI),
                "detail": "Web 本地快照已切换；未执行 Milvus 集合或分区版本同步",
            },
            "neo4j": {
                "status": "not_synced",
                "configured": bool(os.getenv("KG_NEO4J_URI", cfg.NEO4J_URI)),
                "uri": os.getenv("KG_NEO4J_URI", cfg.NEO4J_URI),
                "detail": "Web 本地快照已切换；未执行 Neo4j 图谱版本同步",
            },
        },
    }


def _publication_with_manifest(active: Dict[str, Any]) -> Dict[str, Any]:
    payload = dict(active)
    try:
        manifest = KB_PUBLICATION.active_manifest()
        if manifest is not None:
            manifest = dict(manifest)
            manifest["stale"] = not KB_PUBLICATION.manifest_matches_active()
        payload["manifest"] = manifest
    except PublicationError:
        payload["manifest"] = None
    return payload


def _health() -> Dict[str, Any]:
    neo4j = _probe_neo4j()
    bge = _probe_bge()
    vector_store = _probe_vector_store()
    weather = _weather_health()
    qcr3 = _qcr3_status()
    active: Dict[str, Any] | None = None
    active_error = ""
    try:
        active = KB_PUBLICATION.active()
    except PublicationError as exc:
        active_error = str(exc)
    readiness = build_readiness(
        _readiness_components(
            active=active,
            active_error=active_error,
            neo4j=neo4j,
            bge=bge,
            vector_store=vector_store,
            weather=weather,
            qcr3=qcr3,
        ),
        checked_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        version=APP_VERSION,
        release_id=(active or {}).get("active_release_id"),
    )
    return {
        "server": "ok",
        "status": readiness["status"],
        "version": APP_VERSION,
        "r13_config_id": R13_CONFIG_ID,
        "active_publication": active,
        "readiness": readiness,
        "neo4j": neo4j,
        "bge": bge,
        "milvus": {
            "ok": bool(vector_store.get("ok")),
            "uri": vector_store.get("uri"),
            "status": vector_store.get("status"),
            "detail": vector_store.get("detail"),
        },
        "llm": {
            "ok": bool(len(cfg.KG_LLM_BACKENDS)),
            "model": cfg.KG_MODEL,
            "backends": len(cfg.KG_LLM_BACKENDS),
            "active": get_llm_runtime_status().get("active_backend"),
        },
        "weather": weather,
        "qcr3": qcr3,
    }


def _import_audit_log() -> ImportAuditLog:
    return ImportAuditLog(KB_INGESTION.import_dir / "import_audit.jsonl")


def _write_import_audit(event: Dict[str, Any]) -> None:
    try:
        _import_audit_log().append(event)
    except Exception as exc:
        print(f"[WEBAPP][AUDIT] failed to append import audit: {exc}", flush=True)


def _same_origin_write(request: Request) -> bool:
    fetch_site = request.headers.get("sec-fetch-site", "").strip().lower()
    if fetch_site == "cross-site":
        return False
    source = (
        request.headers.get("origin", "").strip()
        or request.headers.get("referer", "").strip()
    )
    if not source:
        # CLI clients and older embedded browsers do not send either header.
        # SameSite=Lax remains the second line of defence for cookie-backed POSTs.
        return True
    parsed = urlsplit(source)
    if not parsed.netloc:
        return False
    origin_key = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
    if origin_key in KB_WRITE_ALLOWED_ORIGINS:
        return True
    return parsed.netloc.casefold() == request.url.netloc.casefold()


app = FastAPI(title="适禾 Demo", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def enforce_same_origin_writes(request: Request, call_next):
    path = request.url.path
    protected = (
        path in {
            "/api/session/role",
            "/api/auth/enter",
            "/api/auth/login",
            "/api/auth/logout",
        }
        or path.startswith("/api/admin/")
    )
    if request.method.upper() in {"POST", "PUT", "PATCH", "DELETE"} and protected:
        if not _same_origin_write(request):
            return JSONResponse(
                status_code=403,
                content={"detail": "拒绝跨站管理员写请求"},
            )
    return await call_next(request)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    return _health()


@app.get("/api/session")
def api_session(request: Request) -> Dict[str, Any]:
    return {
        "ok": True,
        **_public_role_session(_current_role_session(request)),
    }


@app.get("/api/auth/accounts")
def api_auth_accounts() -> Dict[str, Any]:
    role_order = {"user": 0, "admin": 1, "superadmin": 2}
    accounts = sorted(
        list_public_accounts(),
        key=lambda item: (role_order.get(item.get("role"), 9), item.get("username") or ""),
    )
    return {"ok": True, "accounts": accounts}


@app.post("/api/auth/enter")
def api_auth_enter(
    req: ExperienceLoginRequest,
    request: Request,
    response: Response,
) -> Dict[str, Any]:
    if req.role == "superadmin":
        raise HTTPException(
            status_code=403,
            detail="超级管理员账户需要通过密码验证后进入",
        )
    current = _current_role_session(request)
    if current.get("authenticated") and current.get("role") != req.role:
        raise HTTPException(
            status_code=403,
            detail="当前会话已登录，请先退出后再切换体验账户",
        )
    account = get_experience_account(req.role)
    if account is None:
        raise HTTPException(status_code=404, detail="体验账户不存在")
    _set_role_cookie(
        response,
        account["role"],
        username=account["username"],
        display_name=account["display_name"],
    )
    session = {
        "role": account["role"],
        "username": account["username"],
        "display_name": account["display_name"],
        "authenticated": True,
        "exp": int(time.time()) + SESSION_TTL_S,
    }
    return {
        "ok": True,
        **_public_role_session(session),
    }


@app.post("/api/auth/login")
def api_auth_login(req: LoginRequest, response: Response) -> Dict[str, Any]:
    account, status = authenticate_account(req.username, req.password, req.role)
    if status == "role_mismatch":
        raise HTTPException(status_code=403, detail="所选身份与账号角色不一致，请切换身份后重试")
    if status != "ok" or account is None:
        raise HTTPException(status_code=401, detail="账号或密码不正确")
    _set_role_cookie(
        response,
        account["role"],
        username=account["username"],
        display_name=account["display_name"],
    )
    session = {
        "role": account["role"],
        "username": account["username"],
        "display_name": account["display_name"],
        "authenticated": True,
        "exp": int(time.time()) + SESSION_TTL_S,
    }
    return {
        "ok": True,
        **_public_role_session(session),
    }


@app.post("/api/auth/logout")
def api_auth_logout(response: Response) -> Dict[str, Any]:
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        secure=COOKIE_SECURE,
        httponly=True,
        samesite="lax",
    )
    return {"ok": True}


@app.post("/api/session/role")
def api_session_role(req: RoleRequest) -> Dict[str, Any]:
    raise HTTPException(
        status_code=403,
        detail="当前身份由登录账号决定，请退出后使用对应账号重新登录",
    )


@app.get("/api/documents/{doc_id}/source")
def api_document_source(doc_id: int, title: str = "") -> Dict[str, Any]:
    try:
        document, pdf_path = _resolve_document_pdf(doc_id, title=title[:300])
        runtime = _runtime_data()
        resolved_id = int(document.get("doc_id") or doc_id)
        chunks_payload = {"items": [], "pagination": {"total": 0}}
        if pdf_path is None:
            chunks_payload = runtime["kb_store"].list_chunks(
                resolved_id,
                page=1,
                page_size=100,
            )
        return {
            "ok": True,
            "doc_id": resolved_id,
            "title": document.get("title") or document.get("source_name") or f"文献 {doc_id}",
            "source_name": document.get("source_name") or "",
            "pdf_available": pdf_path is not None,
            "pdf_url": f"/api/documents/{resolved_id}/pdf" if pdf_path is not None else "",
            "pdf_page_count": _pdf_page_count(pdf_path),
            "source_kind": "pdf" if pdf_path is not None else "extracted_text",
            "text_chunks": chunks_payload.get("items") or [],
            "text_chunk_total": int((chunks_payload.get("pagination") or {}).get("total") or 0),
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该文献") from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/documents/{doc_id}/pages/{page_no}.png")
def api_document_page_image(doc_id: int, page_no: int) -> Response:
    try:
        _, pdf_path = _resolve_document_pdf(doc_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该文献") from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if pdf_path is None:
        raise HTTPException(status_code=404, detail="该文献没有可用的原始 PDF")
    if page_no < 1:
        raise HTTPException(status_code=404, detail="页码必须从 1 开始")
    try:
        import fitz

        with fitz.open(str(pdf_path)) as document:
            if page_no > document.page_count:
                raise HTTPException(status_code=404, detail="页码超出文献范围")
            page = document.load_page(page_no - 1)
            pixmap = page.get_pixmap(
                matrix=fitz.Matrix(1.8, 1.8),
                colorspace=fitz.csRGB,
                alpha=False,
            )
            payload = pixmap.tobytes("png")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF 页面渲染失败：{exc}") from exc
    return Response(
        content=payload,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.get("/api/documents/{doc_id}/pdf")
def api_document_pdf(doc_id: int) -> FileResponse:
    try:
        _, pdf_path = _resolve_document_pdf(doc_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该文献") from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if pdf_path is None:
        raise HTTPException(status_code=404, detail="该文献没有可用的原始 PDF")
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=pdf_path.name,
        content_disposition_type="inline",
    )


@app.get("/api/admin/overview")
def api_admin_overview(session: Dict[str, Any] = Depends(require_admin)) -> Dict[str, Any]:
    runtime = _runtime_data()
    active = runtime["active"]
    dataset_dir = Path(runtime["dataset_dir"])
    active_payload = _publication_with_manifest(active)
    manifest = active_payload.get("manifest")
    readiness = _health()["readiness"]
    metadata_path = _document_metadata_path()
    evidence_path = next(
        (path for path in (dataset_dir / "06_evidence.jsonl", EVIDENCE_PATH) if path.is_file()),
        EVIDENCE_PATH,
    )
    explicit_evidence_page_path = next(
        (
            path
            for path in (EVIDENCE_PAGE_MAP_PATH, dataset_dir / "evidence_page_map.jsonl")
            if path.is_file()
        ),
        None,
    )
    evidence_page_path = explicit_evidence_page_path or evidence_path
    data_sources = [
        {
            "key": "knowledge_base",
            "label": "活动知识库",
            "path": str(dataset_dir),
            "ready": (dataset_dir / "01_documents.json").is_file(),
            "release_id": active.get("active_release_id"),
            "source": active.get("source"),
        },
        {
            "key": "documents",
            "label": "文献登记",
            "path": str(metadata_path or DOCS_PATH),
            "configured_path": str(DOCS_PATH),
            "ready": metadata_path is not None,
            "fallback_used": bool(metadata_path and metadata_path != DOCS_PATH),
        },
        {
            "key": "evidence",
            "label": "证据文本",
            "path": str(evidence_path),
            "configured_path": str(EVIDENCE_PATH),
            "ready": evidence_path.is_file(),
            "fallback_used": evidence_path != EVIDENCE_PATH,
        },
        {
            "key": "evidence_pages",
            "label": "证据页码映射",
            "path": str(evidence_page_path),
            "configured_path": str(EVIDENCE_PAGE_MAP_PATH),
            "ready": bool(explicit_evidence_page_path or evidence_path.is_file()),
            "fallback_used": explicit_evidence_page_path is None,
        },
        {
            "key": "qa",
            "label": "问答数据",
            "path": str(QA_PATH),
            "ready": QA_PATH.is_file(),
        },
    ]
    return {
        "ok": True,
        "session": _public_role_session(session),
        "knowledge_domain": "玉米南方锈病",
        "active_publication": active_payload,
        "release_manifest": manifest,
        "readiness": readiness,
        "runtime": {
            "version": runtime.get("version"),
            "dataset_dir": runtime.get("dataset_dir"),
            "documents": runtime.get("graph_summary", {}).get("documents"),
            "entities": runtime.get("graph_summary", {}).get("entities"),
            "facts": runtime.get("graph_summary", {}).get("facts"),
            "evidence": runtime.get("graph_summary", {}).get("evidence"),
        },
        "data_sources": data_sources,
        "admin_actions": list(ROLE_CAPABILITIES.get(session.get("role"), [])),
        "read_only": session.get("role") != "superadmin",
    }


@app.get("/api/admin/kb/publication")
def api_admin_kb_publication(
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        status = KB_PUBLICATION.status()
        status["active_import_status"] = KB_INGESTION.summary().get("status_counts", {})
        return status
    except PublicationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/admin/kb/releases")
def api_admin_kb_releases(
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        active = KB_PUBLICATION.active()
        items = KB_PUBLICATION.releases()
        return {
            "ok": True,
            "active": active,
            "items": items,
            "history": KB_PUBLICATION.history(20),
            "total": len(items),
            "release_root": str(KB_PUBLICATION.release_root),
        }
    except PublicationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/admin/kb/releases/{release_id}/review/summary")
def api_admin_kb_release_review_summary(
    release_id: str,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        return KB_FACT_REVIEW.summary(release_id)
    except (FactReviewError, ReleaseError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/admin/kb/releases/{release_id}/normalization/review/summary")
def api_admin_kb_release_normalization_summary(
    release_id: str,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        return KB_NORMALIZATION_REVIEW.summary(release_id)
    except (NormalizationReviewError, ReleaseError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/admin/kb/releases/{release_id}/normalization/review/candidates")
def api_admin_kb_release_normalization_candidates(
    release_id: str,
    status: str = "",
    category: str = "",
    q: str = "",
    page: int = 1,
    page_size: int = 30,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        return KB_NORMALIZATION_REVIEW.list_candidates(
            release_id,
            status=status,
            category=category,
            query=q,
            page=page,
            page_size=page_size,
        )
    except (NormalizationReviewError, ReleaseError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/admin/kb/releases/{release_id}/normalization/review/candidates/{candidate_id}")
def api_admin_kb_release_normalization_candidate(
    release_id: str,
    candidate_id: str,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        return KB_NORMALIZATION_REVIEW.get_candidate(release_id, candidate_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该归一化候选") from exc
    except (NormalizationReviewError, ReleaseError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/admin/kb/releases/{release_id}/normalization/review/decisions")
def api_admin_kb_release_normalization_decisions(
    release_id: str,
    payload: NormalizationReviewDecisionRequest,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        return KB_NORMALIZATION_REVIEW.decide(
            release_id,
            candidate_ids=payload.candidate_ids,
            action=payload.action,
            actor=str(session.get("role") or "admin"),
            note=payload.note,
            edited_canonical=payload.edited_canonical,
        )
    except (NormalizationReviewError, ReleaseError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/admin/kb/releases/{release_id}/normalization/review/apply")
def api_admin_kb_release_normalization_apply(
    release_id: str,
    actor: str = "系统管理员",
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        root = release_dir(KB_RELEASE_ROOT, release_id)
        result = KB_NORMALIZATION_REVIEW.apply(release_id, actor=actor[:160])
        meta = read_release(root)
        target_ids = [int(value) for value in (meta.get("target_doc_ids") or [])]
        validation = validate_release(root, expected_doc_ids=target_ids, through_step=12)
        if not validation.get("ok"):
            raise NormalizationReviewError(
                "归一化审核应用后完整性校验失败：" + "；".join(validation.get("errors", [])[:5])
            )
        state = str(result.get("state") or "prepared")
        update_release_meta(
            root,
            state=state,
            validation=validation,
            prepared_at=(time.strftime("%Y-%m-%d %H:%M:%S") if state == "prepared" else None),
        )
        registry_result = None
        registry_warning = None
        job_doc_id = int(meta.get("job_doc_id") or 0)
        if job_doc_id:
            try:
                if state == "review_required":
                    registry_result = KB_INGESTION.update_review_stage(
                        job_doc_id,
                        release_id=release_id,
                        review_kind="facts",
                        candidate_count=int((result.get("fact_review") or {}).get("total") or 0),
                    )
                elif state == "prepared":
                    registry_result = KB_INGESTION.mark_review_applied(
                        job_doc_id,
                        release_id=release_id,
                    )
            except (InvalidTransition, InvalidUpload) as exc:
                registry_warning = f"归一化审核已应用，但任务状态未同步：{exc}"
        return {
            **result,
            "validation": validation,
            "registry": registry_result,
            "warning": registry_warning,
        }
    except (NormalizationReviewError, ReleaseError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/admin/kb/releases/{release_id}/review/candidates")
def api_admin_kb_release_review_candidates(
    release_id: str,
    status: str = "",
    type: str = "",
    risk: str = "",
    q: str = "",
    page: int = 1,
    page_size: int = 25,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        return KB_FACT_REVIEW.list_candidates(
            release_id,
            status=status,
            candidate_type=type,
            risk=risk,
            query=q,
            page=page,
            page_size=page_size,
        )
    except (FactReviewError, ReleaseError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/admin/kb/releases/{release_id}/review/candidates/{candidate_id}")
def api_admin_kb_release_review_candidate(
    release_id: str,
    candidate_id: str,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        return KB_FACT_REVIEW.get_candidate(release_id, candidate_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该事实候选") from exc
    except (FactReviewError, ReleaseError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/admin/kb/releases/{release_id}/review/decisions")
def api_admin_kb_release_review_decisions(
    release_id: str,
    payload: FactReviewDecisionRequest,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        return KB_FACT_REVIEW.decide(
            release_id,
            candidate_ids=payload.candidate_ids,
            action=payload.action,
            actor=str(session.get("role") or "admin"),
            note=payload.note,
            edited_fact=payload.edited_fact,
            target_fact_id=payload.target_fact_id,
        )
    except (FactReviewError, ReleaseError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/admin/kb/releases/{release_id}/review/apply")
def api_admin_kb_release_review_apply(
    release_id: str,
    actor: str = "系统管理员",
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        root = release_dir(KB_RELEASE_ROOT, release_id)
        result = KB_FACT_REVIEW.apply(release_id, actor=actor[:160])
        meta = read_release(root)
        target_ids = [int(value) for value in (meta.get("target_doc_ids") or [])]
        validation = validate_release(root, expected_doc_ids=target_ids, through_step=12)
        if not validation.get("ok"):
            raise FactReviewError(
                "审核后事实表校验失败：" + "；".join(validation.get("errors", [])[:5])
            )
        update_release_meta(
            root,
            state="prepared",
            review_state="applied",
            prepared_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            validation=validation,
        )
        registry_result = None
        registry_warning = None
        job_doc_id = int(meta.get("job_doc_id") or 0)
        if job_doc_id:
            try:
                registry_result = KB_INGESTION.mark_review_applied(
                    job_doc_id,
                    release_id=release_id,
                )
            except (InvalidTransition, InvalidUpload) as exc:
                registry_warning = f"事实审核已应用，但任务状态未同步：{exc}"
        return {
            **result,
            "validation": validation,
            "registry": registry_result,
            "warning": registry_warning,
        }
    except (FactReviewError, ReleaseError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/admin/kb/releases/{release_id}/publish")
async def api_admin_kb_release_publish(
    release_id: str,
    confirm: bool = False,
    actor: str = "系统管理员",
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    if not confirm:
        raise HTTPException(status_code=400, detail="发布活动版本需要 confirm=true")

    def _run() -> Dict[str, Any]:
        holder: Dict[str, Any] = {}

        def prepare(dataset_dir: Path, meta: Dict[str, Any], validation: Dict[str, Any]) -> Dict[str, Any]:
            target_ids = [int(value) for value in (meta.get("target_doc_ids") or [])]
            _assert_registry_ready_for_release(target_ids)
            holder["stores"] = _warm_runtime_stores(dataset_dir)
            return _activation_manifest_context(holder["stores"], dataset_dir)

        result = KB_PUBLICATION.publish(release_id, actor=actor[:160], prepare=prepare)
        snapshot = _make_runtime_snapshot(result["active"], holder["stores"])
        _install_runtime_snapshot(snapshot)
        warning = result.get("manifest_warning") or None
        try:
            sync_result = KB_INGESTION.sync_active_release(
                release_id=result["active"].get("active_release_id"),
                target_doc_ids=result["target_doc_ids"],
                activated_at=result["active"].get("activated_at"),
            )
        except (InvalidTransition, InvalidUpload, OSError) as exc:
            sync_result = None
            sync_warning = f"活动数据已切换，但登记状态同步失败：{exc}"
            warning = f"{warning}；{sync_warning}" if warning else sync_warning
        return {
            **result,
            "active": snapshot["active"],
            "runtime": {
                "version": snapshot["version"],
                "dataset_dir": snapshot["dataset_dir"],
                "documents": snapshot["graph_summary"].get("documents"),
                "entities": snapshot["graph_summary"].get("entities"),
                "facts": snapshot["graph_summary"].get("facts"),
            },
            "registry_sync": sync_result,
            "warning": warning,
        }

    try:
        return await run_in_threadpool(_run)
    except PublicationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (KnowledgeBaseUnavailable, GraphUnavailable) as exc:
        raise HTTPException(status_code=503, detail=f"新版本索引预热失败：{exc}") from exc


@app.post("/api/admin/kb/publication/rollback")
async def api_admin_kb_publication_rollback(
    target_release_id: str = "",
    confirm: bool = False,
    actor: str = "系统管理员",
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    if not confirm:
        raise HTTPException(status_code=400, detail="回滚活动版本需要 confirm=true")

    def _run() -> Dict[str, Any]:
        holder: Dict[str, Any] = {}

        def prepare(dataset_dir: Path, meta: Dict[str, Any], validation: Dict[str, Any]) -> Dict[str, Any]:
            target_ids = [int(value) for value in (meta.get("target_doc_ids") or [])]
            if target_ids:
                _assert_registry_ready_for_release(target_ids)
            else:
                dataset_ids = []
                documents_path = Path(dataset_dir) / "01_documents.json"
                if documents_path.is_file():
                    rows = json.loads(documents_path.read_text(encoding="utf-8"))
                    dataset_ids = [
                        int(row["doc_id"])
                        for row in rows
                        if isinstance(row, dict) and row.get("doc_id") is not None
                    ]
                _assert_registry_ready_for_release(dataset_ids)
            holder["stores"] = _warm_runtime_stores(dataset_dir)
            return _activation_manifest_context(holder["stores"], dataset_dir)

        result = KB_PUBLICATION.rollback(
            target_release_id or None,
            actor=actor[:160],
            prepare=prepare,
        )
        snapshot = _make_runtime_snapshot(result["active"], holder["stores"])
        _install_runtime_snapshot(snapshot)
        warning = result.get("manifest_warning") or None
        try:
            sync_result = KB_INGESTION.sync_active_release(
                release_id=result["active"].get("active_release_id"),
                target_doc_ids=result["target_doc_ids"],
                activated_at=result["active"].get("activated_at"),
            )
        except (InvalidTransition, InvalidUpload, OSError) as exc:
            sync_result = None
            sync_warning = f"活动数据已回滚，但登记状态同步失败：{exc}"
            warning = f"{warning}；{sync_warning}" if warning else sync_warning
        return {
            **result,
            "active": snapshot["active"],
            "runtime": {
                "version": snapshot["version"],
                "dataset_dir": snapshot["dataset_dir"],
                "documents": snapshot["graph_summary"].get("documents"),
                "entities": snapshot["graph_summary"].get("entities"),
                "facts": snapshot["graph_summary"].get("facts"),
            },
            "registry_sync": sync_result,
            "warning": warning,
        }

    try:
        return await run_in_threadpool(_run)
    except PublicationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (KnowledgeBaseUnavailable, GraphUnavailable) as exc:
        raise HTTPException(status_code=503, detail=f"回滚版本索引预热失败：{exc}") from exc


@app.get("/api/graph/summary")
def api_graph_summary(request: Request) -> Dict[str, Any]:
    try:
        runtime = _runtime_data()
        payload = dict(runtime["graph_store"].summary())
        admin = _is_admin_request(request)
        payload.update(
            {
                "role": "admin" if admin else "user",
                "publication": runtime["active"],
                "capabilities": {
                    "depth": 2 if admin else 1,
                    "predicate_filter": admin,
                    "relation_query": admin,
                    "path_query": admin,
                },
            }
        )
        return payload
    except GraphUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/graph/overview")
def api_graph_overview(request: Request) -> Dict[str, Any]:
    try:
        return _runtime_data()["graph_store"].overview(
            include_internal=_is_admin_request(request),
        )
    except GraphUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/graph/search")
def api_graph_search(q: str = "", limit: int = 12) -> Dict[str, Any]:
    try:
        return _runtime_data()["graph_store"].search(q[:120], limit=limit)
    except GraphUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/graph/node")
def api_graph_node(
    entity: str,
    request: Request,
) -> Dict[str, Any]:
    try:
        return _runtime_data()["graph_store"].node(
            entity[:160],
            include_internal=_is_admin_request(request),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该图谱实体") from exc
    except GraphUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/graph/neighbors")
def api_graph_neighbors(
    entity: str,
    request: Request,
    depth: int = 1,
    predicate: str = "",
    limit: int = 72,
) -> Dict[str, Any]:
    admin = _is_admin_request(request)
    depth = max(1, min(int(depth), 2))
    if depth > 1 and not admin:
        raise HTTPException(status_code=403, detail="两跳查询需要系统管理员权限")
    if predicate.strip() and not admin:
        raise HTTPException(status_code=403, detail="关系过滤需要系统管理员权限")
    try:
        return _runtime_data()["graph_store"].neighbors(
            entity[:160],
            depth=depth,
            predicate=predicate[:80],
            limit=limit,
            include_internal=admin,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该图谱实体") from exc
    except GraphUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/admin/graph/relation")
def api_admin_graph_relation(
    subject: str = "",
    predicate: str = "",
    object_name: str = Query(default="", alias="object"),
    limit: int = 20,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        return _runtime_data()["graph_store"].query_relations(
            subject=subject[:160],
            predicate=predicate[:80],
            object_name=object_name[:160],
            limit=limit,
            include_internal=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GraphUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/admin/graph/path")
def api_admin_graph_path(
    source: str,
    target: str,
    max_hops: int = 3,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        return _runtime_data()["graph_store"].path(
            source[:160],
            target[:160],
            max_hops=max_hops,
            include_internal=True,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="路径端点不存在于图谱中") from exc
    except GraphUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/admin/kb/summary")
def api_admin_kb_summary(
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        runtime = _runtime_data()
        runtime["kb_store"].prewarm_asset_search_index()
        payload = KB_DRAFT_STORE.apply_summary(
            runtime["kb_store"], runtime["kb_store"].summary()
        )
        payload = KB_RISK_REVIEW.summary(runtime["kb_store"], payload)
        payload["publication"] = _publication_with_manifest(runtime["active"])
        return payload
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/admin/kb/documents")
def api_admin_kb_documents(
    q: str = "",
    page: int = 1,
    page_size: int = 15,
    sort: str = "doc_id",
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        runtime = _runtime_data()
        payload = KB_DRAFT_STORE.list_documents(
            runtime["kb_store"],
            query=q[:200],
            page=page,
            page_size=page_size,
            sort=sort,
        )
        return KB_RISK_REVIEW.apply_list(runtime["kb_store"], payload)
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/admin/kb/documents/{doc_id}")
def api_admin_kb_document(
    doc_id: int,
    preview_limit: int = 8,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        runtime = _runtime_data()
        payload = KB_DRAFT_STORE.get_document(
            runtime["kb_store"],
            doc_id,
            preview_limit=max(1, min(preview_limit, 30)),
        )
        return KB_RISK_REVIEW.apply_document(runtime["kb_store"], payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该文献") from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/admin/kb/documents/{doc_id}/risks/review")
def api_admin_kb_review_risks(
    doc_id: int,
    payload: RiskReviewRequest,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    finding_ids = list(payload.finding_ids)
    if payload.finding_id:
        finding_ids.append(payload.finding_id)
    try:
        runtime = _runtime_data()
        return KB_RISK_REVIEW.decide(
            runtime["kb_store"],
            doc_id,
            finding_ids,
            status=payload.status,
            note=payload.note,
            reviewer=str(session.get("role") or "admin"),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该文献") from exc
    except RiskReviewError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/admin/kb/risks/cancel-open")
def api_admin_kb_cancel_open_risks(
    payload: CancelOpenRiskRequest,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        runtime = _runtime_data()
        return KB_RISK_REVIEW.cancel_open(
            runtime["kb_store"],
            status=payload.status,
            note=payload.note,
            reviewer=str(session.get("role") or "admin"),
        )
    except RiskReviewError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/admin/kb/documents/{doc_id}/evidence")
def api_admin_kb_document_evidence(
    doc_id: int,
    q: str = "",
    draft_only: bool = False,
    page: int = 1,
    page_size: int = 20,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        runtime = _runtime_data()
        return KB_DRAFT_STORE.list_evidence(
            runtime["kb_store"],
            doc_id,
            page=page,
            page_size=page_size,
            query=q[:200],
            draft_only=draft_only,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该文献") from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/admin/kb/documents/{doc_id}/chunks")
def api_admin_kb_document_chunks(
    doc_id: int,
    q: str = "",
    page: int = 1,
    page_size: int = 20,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        runtime = _runtime_data()
        return runtime["kb_store"].list_chunks(
            doc_id,
            page=page,
            page_size=page_size,
            query=q[:200],
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该文献") from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/admin/kb/documents/{doc_id}/keypoints")
def api_admin_kb_document_keypoints(
    doc_id: int,
    q: str = "",
    page: int = 1,
    page_size: int = 20,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        runtime = _runtime_data()
        return runtime["kb_store"].list_keypoints(
            doc_id,
            page=page,
            page_size=page_size,
            query=q[:200],
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该文献") from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/admin/kb/documents/{doc_id}/facts")
def api_admin_kb_document_facts(
    doc_id: int,
    q: str = "",
    draft_only: bool = False,
    page: int = 1,
    page_size: int = 20,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        runtime = _runtime_data()
        return KB_DRAFT_STORE.list_facts(
            runtime["kb_store"],
            doc_id,
            page=page,
            page_size=page_size,
            query=q[:200],
            draft_only=draft_only,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该文献") from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/admin/kb/documents/{doc_id}/evidence/drafts")
def api_admin_kb_create_evidence_draft(
    doc_id: int,
    payload: EvidenceDraftRequest,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        runtime = _runtime_data()
        return KB_DRAFT_STORE.create_evidence(
            runtime["kb_store"],
            doc_id,
            payload.model_dump(),
            actor=str(session.get("role") or "admin"),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该文献") from exc
    except DraftEditError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.put("/api/admin/kb/documents/{doc_id}/evidence/drafts/{evidence_uid}")
def api_admin_kb_update_evidence_draft(
    doc_id: int,
    evidence_uid: str,
    payload: EvidenceDraftRequest,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        runtime = _runtime_data()
        return KB_DRAFT_STORE.update_evidence(
            runtime["kb_store"],
            doc_id,
            evidence_uid,
            payload.model_dump(),
            actor=str(session.get("role") or "admin"),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该证据") from exc
    except DraftConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except DraftEditError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.delete("/api/admin/kb/documents/{doc_id}/evidence/drafts/{evidence_uid}")
def api_admin_kb_delete_evidence_draft(
    doc_id: int,
    evidence_uid: str,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        runtime = _runtime_data()
        return KB_DRAFT_STORE.delete_evidence(
            runtime["kb_store"],
            doc_id,
            evidence_uid,
            actor=str(session.get("role") or "admin"),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该证据") from exc
    except DraftConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except DraftEditError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/admin/kb/documents/{doc_id}/facts/drafts")
def api_admin_kb_create_fact_draft(
    doc_id: int,
    payload: FactDraftRequest,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        runtime = _runtime_data()
        return KB_DRAFT_STORE.create_fact(
            runtime["kb_store"],
            doc_id,
            payload.model_dump(),
            actor=str(session.get("role") or "admin"),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该文献") from exc
    except DraftEditError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.put("/api/admin/kb/documents/{doc_id}/facts/drafts/{fact_id}")
def api_admin_kb_update_fact_draft(
    doc_id: int,
    fact_id: str,
    payload: FactDraftRequest,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        runtime = _runtime_data()
        return KB_DRAFT_STORE.update_fact(
            runtime["kb_store"],
            doc_id,
            fact_id,
            payload.model_dump(),
            actor=str(session.get("role") or "admin"),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该事实") from exc
    except DraftConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except DraftEditError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.delete("/api/admin/kb/documents/{doc_id}/facts/drafts/{fact_id}")
def api_admin_kb_delete_fact_draft(
    doc_id: int,
    fact_id: str,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        runtime = _runtime_data()
        return KB_DRAFT_STORE.delete_fact(
            runtime["kb_store"],
            doc_id,
            fact_id,
            actor=str(session.get("role") or "admin"),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该事实") from exc
    except DraftConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except DraftEditError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/admin/kb/drafts")
def api_admin_kb_drafts(
    doc_id: Optional[int] = None,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        return KB_DRAFT_STORE.list_drafts(_runtime_data()["kb_store"], doc_id=doc_id)
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.delete("/api/admin/kb/drafts/{draft_id}")
def api_admin_kb_discard_draft(
    draft_id: str,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        return KB_DRAFT_STORE.discard_draft(
            _runtime_data()["kb_store"],
            draft_id,
            actor=str(session.get("role") or "admin"),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到该草稿") from exc
    except DraftEditError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KnowledgeBaseUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/admin/kb/import/summary")
def api_admin_kb_import_summary(
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    return KB_INGESTION.summary()


@app.get("/api/admin/kb/import/jobs")
def api_admin_kb_import_jobs(
    limit: int = 50,
    status: str = "",
    order: str = "asc",
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        return KB_INGESTION.list_jobs(status=status, limit=limit, order=order)
    except InvalidUpload as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/admin/kb/import/leases/recover")
def api_admin_kb_import_recover_leases(
    limit: int = 200,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        return KB_INGESTION.recover_expired_jobs(limit=limit)
    except InvalidUpload as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/admin/kb/import/jobs/{doc_id}")
def api_admin_kb_import_job(
    doc_id: int,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    try:
        return KB_INGESTION.get_job(doc_id)
    except InvalidUpload as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/admin/kb/import/jobs/{doc_id}/heartbeat")
def api_admin_kb_import_heartbeat(
    doc_id: int,
    payload: ImportLeaseRequest,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        return KB_INGESTION.heartbeat(
            doc_id,
            worker_id=payload.worker_id,
            lease_token=payload.lease_token,
        )
    except InvalidUpload as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/admin/kb/import/jobs/{doc_id}/retry")
def api_admin_kb_import_retry(
    doc_id: int,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        return KB_INGESTION.retry(doc_id)
    except InvalidUpload as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/admin/kb/import/jobs/{doc_id}/delete")
def api_admin_kb_import_delete(
    doc_id: int,
    reason: str = "",
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        job = KB_INGESTION.get_job(doc_id)["document"]
        if job.get("status") in {"active", "prepared"}:
            raise HTTPException(
                status_code=409,
                detail="活动或已准备发布的文献不能直接删除；需先切换发布版本",
            )
        return KB_INGESTION.soft_delete(doc_id, reason=reason)
    except InvalidUpload as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/admin/kb/import/jobs/{doc_id}/restore")
def api_admin_kb_import_restore(
    doc_id: int,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    try:
        return KB_INGESTION.restore(doc_id)
    except InvalidUpload as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/admin/kb/import/audit")
def api_admin_kb_import_audit(
    limit: int = 50,
    session: Dict[str, Any] = Depends(require_admin),
) -> Dict[str, Any]:
    items = _import_audit_log().tail(limit=max(1, min(int(limit), 500)))
    return {"ok": True, "items": items, "total": len(items)}


@app.post("/api/admin/kb/import/stage")
async def api_admin_kb_import_stage(
    request: Request,
    filename: str,
    revision_of: Optional[int] = None,
    session: Dict[str, Any] = Depends(require_super_admin),
) -> Dict[str, Any]:
    content_length = _as_int_header(request.headers.get("content-length"))
    client = (request.client.host if request.client else "") or "unknown"
    user_agent = request.headers.get("user-agent", "")[:300]
    audit_base = {
        "event": "kb_import_upload",
        "actor": str(session.get("role") or "admin"),
        "client": client,
        "user_agent": user_agent,
        "filename": filename,
        "revision_of": revision_of,
    }
    allowed, retry_after = KB_IMPORT_LIMITER.hit(f"{client}:{audit_base['actor']}")
    if not allowed:
        _write_import_audit(
            {
                **audit_base,
                "result": "rate_limited",
                "retry_after_seconds": retry_after,
            }
        )
        raise HTTPException(
            status_code=429,
            detail=f"上传过于频繁，请在 {retry_after} 秒后重试",
            headers={"Retry-After": str(retry_after)},
        )
    if content_length and content_length > KB_INGESTION.max_upload_bytes:
        _write_import_audit(
            {
                **audit_base,
                "result": "rejected",
                "detail": "content_length_exceeds_limit",
                "size": content_length,
            }
        )
        raise HTTPException(status_code=413, detail="文件超过知识库导入大小限制")
    payload = await request.body()
    try:
        result = await run_in_threadpool(
            KB_INGESTION.stage_upload,
            filename,
            payload,
            revision_of=revision_of,
        )
        _write_import_audit(
            {
                **audit_base,
                "result": "accepted",
                "decision": result.get("decision"),
                "doc_id": (result.get("document") or {}).get("doc_id"),
                "sha256": result.get("sha256"),
                "size": len(payload),
            }
        )
        return result
    except RevisionConfirmationRequired as exc:
        _write_import_audit(
            {
                **audit_base,
                "result": "revision_confirmation_required",
                "size": len(payload),
                "candidate_count": len(exc.candidates),
            }
        )
        raise HTTPException(
            status_code=409,
            detail={
                "code": "revision_confirmation_required",
                "message": str(exc),
                "candidates": exc.candidates,
            },
        ) from exc
    except InvalidUpload as exc:
        _write_import_audit(
            {
                **audit_base,
                "result": "rejected",
                "detail": str(exc),
                "size": len(payload),
            }
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/meta")
def api_meta() -> Dict[str, Any]:
    authors = _doc_authors()
    qcr3 = _qcr3_status()
    return {
        "title": "适禾 · 懂情境更懂农业",
        "version": APP_VERSION,
        "r13_config_id": R13_CONFIG_ID,
        "retrieval_pipeline": "R13 + QCR-3",
        "qcr3": {
            "enabled": qcr3.get("enabled"),
            "ready": qcr3.get("ready"),
            "model": qcr3.get("model"),
            "model_count": qcr3.get("model_count"),
            "features": qcr3.get("features") or [],
            "fusion_top_k": qcr3.get("fusion_top_k"),
            "pool_size": qcr3.get("pool_size"),
            "loaded": qcr3.get("loaded"),
            "ce_loaded": qcr3.get("ce_loaded"),
        },
        "knowledge_domain": "玉米南方锈病",
        "knowledge_domain_label": "当前知识域：玉米南方锈病",
        "modes": [
            {
                "id": key,
                "label": value["label"],
                "description": value["description"],
                "requires_bge": True,
            }
            for key, value in MODE_CONFIG.items()
        ],
        "default_mode": "r13",
        "question_normalization": {
            "enabled": True,
            "method": "planner_rewritten_question",
        },
        "examples": EXAMPLES,
        "demo_questions": DEMO_QUESTIONS,
        "default_location": DEFAULT_WEATHER_LOCATION,
        "documents": [
            {"doc_id": doc_id, "title": title, "author": authors.get(doc_id, "")}
            for doc_id, title in sorted(
                _doc_titles().items(),
                key=lambda item: int(item[0]) if str(item[0]).isdigit() else str(item[0]),
            )
        ],
        "weather_enabled": (
            WEATHER_MODE in {"replay", "historical_replay"}
            or bool(
                os.getenv("QWEATHER_API_HOST")
                and (
                    os.getenv("QWEATHER_API_KEY")
                    or os.getenv("QWEATHER_BEARER_TOKEN")
                )
            )
        ),
        "weather_mode": WEATHER_MODE,
        "weather_scenario_date": WEATHER_SCENARIO_DATE or None,
        "weather_scenario_label": WEATHER_SCENARIO_LABEL,
        "plan_cache_size": len(PLAN_CACHE) if PLAN_CACHE_LOADED else None,
        "retrieval_cache": {
            "ttl_seconds": RETRIEVAL_CACHE_TTL_S,
            "max_entries": RETRIEVAL_CACHE_MAX_ENTRIES,
            "size": len(RETRIEVAL_CACHE),
            "stats": dict(RETRIEVAL_CACHE_STATS),
        },
        "answer_cache": {
            "ttl_seconds": ANSWER_CACHE_TTL_S,
            "max_entries": ANSWER_CACHE_MAX_ENTRIES,
            "size": len(ANSWER_CACHE),
            "stats": dict(ANSWER_CACHE_STATS),
        },
    }


@app.get("/api/evidence-pages")
def api_evidence_pages() -> Dict[str, Any]:
    fields = ("pdf_page_start", "pdf_page_end", "pdf_pages", "pdf_page_exact", "page_status")
    return {
        "pages": {
            evidence_uid: {field: row.get(field) for field in fields}
            for evidence_uid, row in _evidence_pages().items()
        }
    }


@app.get("/api/examples")
def api_examples() -> List[Dict[str, Any]]:
    return EXAMPLES


@app.get("/api/weather")
def api_weather(location: str = DEFAULT_WEATHER_LOCATION, days: int = 3) -> Dict[str, Any]:
    service = _get_weather_service()
    if service is None:
        raise HTTPException(
            status_code=503,
            detail="天气服务未配置：请检查 WEATHER_MODE 或和风天气凭据。",
        )
    location = (location or DEFAULT_WEATHER_LOCATION).strip()
    days = max(0, min(int(days), 7))
    payload = service.resolve({
        "needed": True,
        "location": location,
        "date": today_shanghai().isoformat(),
        "forecast_days": days,
        "reason": "页面天气卡",
    })
    return {"ok": True, "weather": _public_weather(payload)}


@app.post("/api/query")
async def api_query(req: QueryRequest) -> Dict[str, Any]:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")

    def _run() -> Dict[str, Any]:
        started = time.time()
        _load_plan_cache()
        pipeline = _get_pipeline(req.mode)
        planner_question = _merge_session_context(question, req.session_context)
        plan = None
        if req.replay_plan and not _looks_weather_related(question):
            plan = PLAN_CACHE.get(question)
        if plan is None and req.replay_plan and req.use_llm_planner:
            plan = _runtime_plan_cache_get(planner_question)
        used_cached_plan = plan is not None
        use_llm_planner = bool(req.use_llm_planner and plan is None)
        used_cached_retrieval = False
        used_cached_answer = False

        with PIPELINE_LOCK:
            old_planner = pipeline.use_llm_planner
            old_auditor = pipeline.use_llm_auditor
            old_synthesizer = pipeline.use_llm_synthesizer
            old_final_top_k = pipeline.final_top_k
            try:
                pipeline.use_llm_planner = use_llm_planner
                pipeline.use_llm_auditor = bool(req.use_llm_auditor)
                pipeline.use_llm_synthesizer = bool(req.use_llm_synthesizer)
                pipeline.final_top_k = int(req.top_k)
                configure_llm_runtime(max_calls=0, reset=True)
                if plan is None:
                    plan = pipeline.prepare_plan(planner_question)
                    if req.replay_plan and req.use_llm_planner:
                        _runtime_plan_cache_store(planner_question, plan)
                cache_key = _retrieval_cache_key(
                    question,
                    mode=req.mode,
                    top_k=int(req.top_k),
                    use_llm_auditor=bool(req.use_llm_auditor),
                    session_context=req.session_context,
                    plan=plan,
                )
                answer_key = _answer_cache_key(
                    question,
                    mode=req.mode,
                    top_k=int(req.top_k),
                    use_llm_auditor=bool(req.use_llm_auditor),
                    session_context=req.session_context,
                    plan=plan,
                )
                cached = None
                if not (plan or {}).get("need_clarification"):
                    cached = _retrieval_cache_get(cache_key)
                cached_answer = None
                if cached is not None and req.use_llm_synthesizer:
                    cached_answer = _answer_cache_get(
                        answer_key,
                        allow_live_weather=WEATHER_MODE
                        in {"replay", "historical_replay"},
                    )
                if cached is not None:
                    used_cached_retrieval = True
                    used_cached_answer = cached_answer is not None
                    state = pipeline.run_with_cached_retrieval(
                        question,
                        plan,
                        fused_results=cached.get("fused_results") or [],
                        audit=cached.get("audit") or {},
                        sub_question_plans=cached.get("sub_question_plans") or [],
                        view_counts=cached.get("view_counts") or {},
                        secondary_done=bool(cached.get("secondary_done", True)),
                        answer_override=cached_answer,
                    )
                else:
                    state = pipeline.run_with_plan(question, plan)
                    if not (plan or {}).get("need_clarification"):
                        _retrieval_cache_store(cache_key, state)
                if (
                    req.use_llm_synthesizer
                    and not used_cached_answer
                    and not (plan or {}).get("need_clarification")
                ):
                    weather = state.get("weather") or {}
                    weather_dependent = (
                        WEATHER_MODE not in {"replay", "historical_replay"}
                        and bool(
                            weather.get("values")
                            or weather.get("current")
                            or (weather.get("forecast") or {}).get("days")
                            or weather.get("status") == "error"
                        )
                    )
                    _answer_cache_store(
                        answer_key,
                        state.get("answer") or {},
                        weather_dependent=weather_dependent,
                    )
            finally:
                pipeline.use_llm_planner = old_planner
                pipeline.use_llm_auditor = old_auditor
                pipeline.use_llm_synthesizer = old_synthesizer
                pipeline.final_top_k = old_final_top_k

        result = _public_result(
            state,
            mode=req.mode,
            elapsed=time.time() - started,
            include_raw=req.include_raw,
        )
        result["used_cached_plan"] = used_cached_plan
        result["used_cached_retrieval"] = used_cached_retrieval
        result["used_cached_answer"] = used_cached_answer
        result["question"] = question
        result["input_question"] = question
        plan_rewritten = str((state.get("plan") or {}).get("rewritten_question") or "").strip()
        normalized_question = plan_rewritten or question
        result["normalized_question"] = normalized_question
        result["question_normalization"] = {
            "enabled": True,
            "method": "planner_rewritten_question",
            "original_text": question,
            "normalized_text": normalized_question,
            "changed": normalized_question != question,
        }
        result["request_id"] = uuid.uuid4().hex[:12]
        return result

    try:
        return await run_in_threadpool(_run)
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        message = str(exc)
        if "Neo4j" in message or "bolt" in message.lower() or "connection" in message.lower():
            message = (
                "检索服务连接失败，请确认 Neo4j 7690 已启动。"
                f" 原始错误: {message[:400]}"
            )
        raise HTTPException(status_code=500, detail=message) from exc


@app.on_event("startup")
def _startup_qcr3_warmup() -> None:
    if QCR3_ENABLED and QCR3_WARMUP:
        threading.Thread(
            target=_get_qcr3_reranker,
            kwargs={"warmup": True},
            name="qcr3-warmup",
            daemon=True,
        ).start()


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
