# -*- coding: utf-8 -*-
"""
统一配置文件。

建议：
1. 不要把 API Key / Neo4j 密码写死在代码里。
2. 用环境变量配置：
   export KG_API_KEY="你的 API KEY"
   export KG_NEO4J_PASSWORD="你的密码"

默认路径按你的原项目路径写，可按需修改。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from .extraction_profile import active_profile as extraction_active_profile

# ============================================================
# 路径
# ============================================================

# MinerU 输出根目录；程序会递归寻找 layout.json。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MINERU_ROOT_DIR = Path(os.getenv("KG_MINERU_ROOT_DIR", str(PROJECT_ROOT / "data" / "mineru")))

# 新流程输出目录。
OUTPUT_ROOT = Path(os.getenv("KG_OUTPUT_ROOT", str(PROJECT_ROOT / "data" / "knowledge_base")))

# MinerU 文件名。
LAYOUT_FILENAME = os.getenv("KG_LAYOUT_FILENAME", "layout.json")

# ============================================================
# LLM API
# ============================================================

# OpenAI-compatible chat completions endpoint.
# 例如：
#   https://api.siliconflow.cn/v1/chat/completions
#   https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions
# KG_API_URL = os.getenv("KG_API_URL", "https://open.bigmodel.cn/api/paas/v4/chat/completions")
# # # KG_MODEL = os.getenv("KG_MODEL", "Pro/zai-org/GLM-5.1")
# KG_MODEL = os.getenv("KG_MODEL", "glm-4.5-air")

KG_API_URL = os.getenv("KG_API_URL", "https://api.deepseek.com/chat/completions")
KG_API_KEY = os.getenv("KG_API_KEY", "")
# # KG_MODEL = os.getenv("KG_MODEL", "Pro/zai-org/GLM-5.1")
KG_MODEL = os.getenv("KG_MODEL", "deepseek-flash")

#--算力中心
# KG_API_URL = "https://api.scnet.cn/api/llm/v1/chat/completions"

# KG_MODEL = os.getenv("KG_MODEL", "Kimi-K2.6")

KG_TEMPERATURE = float(os.getenv("KG_TEMPERATURE", "0"))
KG_TOP_P = float(os.getenv("KG_TOP_P", "0.8"))
KG_MAX_TOKENS = int(os.getenv("KG_MAX_TOKENS", "4096"))
KG_CONNECT_TIMEOUT = float(os.getenv("KG_CONNECT_TIMEOUT", "10"))
# 这里作为“读取超时”使用；连接超时由 KG_CONNECT_TIMEOUT 单独控制。
KG_REQUEST_TIMEOUT = float(os.getenv("KG_REQUEST_TIMEOUT", "90"))
KG_MAX_RETRIES = int(os.getenv("KG_MAX_RETRIES", "1"))
KG_REQUEST_SLEEP_SECONDS = float(os.getenv("KG_REQUEST_SLEEP_SECONDS", "2"))

# 一个进程内的 LLM 路由按列表顺序工作。当前后端一旦鉴权失败、额度耗尽、
# 模型不可用或连续网络失败，就会被标记为不可用；后续请求会直接从已经切换到
# 的后端开始，不会再次探测前面的后端。
#
# 推荐用 KG_LLM_BACKENDS_JSON 一次性配置，格式见 configs/llm_backends.example.json。
# 也可直接使用下面的 KG_BACKUP_MODELS 列表，通过环境变量补齐备用模型。
KG_BACKUP_MODELS = [
    {
        "name": "backup_1",
        "api_url": os.getenv("KG_BACKUP_1_API_URL", ""),
        "api_key": os.getenv("KG_BACKUP_1_API_KEY", ""),
        "model": os.getenv("KG_BACKUP_1_MODEL", ""),
    },
    {
        "name": "backup_2",
        "api_url": os.getenv("KG_BACKUP_2_API_URL", ""),
        "api_key": os.getenv("KG_BACKUP_2_API_KEY", ""),
        "model": os.getenv("KG_BACKUP_2_MODEL", ""),
    },
]


def _load_json_env(name: str, default):
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"环境变量 {name} 不是合法 JSON: {exc}") from exc


_DEFAULT_LLM_BACKENDS = [
    {"name": "primary", "api_url": KG_API_URL, "api_key": KG_API_KEY, "model": KG_MODEL},
    *[
        item for item in KG_BACKUP_MODELS
        if item.get("api_url") and item.get("api_key") and item.get("model")
    ],
]
KG_LLM_BACKENDS = _load_json_env("KG_LLM_BACKENDS_JSON", _DEFAULT_LLM_BACKENDS)

# 0 表示不限制“逻辑调用”次数；一次 chat_json 算一次逻辑调用，后端重试和
# 故障切换产生的 HTTP 请求不重复计数。
KG_MAX_LLM_CALLS = int(os.getenv("KG_MAX_LLM_CALLS", "0"))
# 有备用后端时，默认不在故障后端上重复等待；无备用后端时仍沿用 KG_MAX_RETRIES。
KG_LLM_BACKEND_RETRIES = int(os.getenv("KG_LLM_BACKEND_RETRIES", "0"))

# 七种消融实验可分别配置独立的后端列表。值为空时继承 KG_LLM_BACKENDS。
# 例如：export KG_ABLATION_V_BACKENDS_JSON='[{"name":"v-key","api_url":"...","api_key":"...","model":"..."}]'
ABLATION_EXPERIMENTS = {
    "V": ["vector_view"],
    "E": ["entity_constraint_view"],
    "R": ["relation_view"],
    "P": ["path_view"],
    # 图证据视图（实体约束 + 关系谓词合并，约束-松弛 + 统一打分）
    "K": ["kg_view"],
    "VE": ["vector_view", "entity_constraint_view"],
    "VR": ["vector_view", "relation_view"],
    "VP": ["vector_view", "path_view"],
    "VK": ["vector_view", "kg_view"],
    "KP": ["kg_view", "path_view"],
    "ER": ["entity_constraint_view", "relation_view"],
    "VER": ["vector_view", "entity_constraint_view", "relation_view"],
    "VERP": ["vector_view", "entity_constraint_view", "relation_view", "path_view"],
    # 历史实验兼容；Web 主入口已固定为 R13，不再运行 VKP。
    "VKP": ["vector_view", "kg_view", "path_view"],
}
ABLATION_LLM_PROFILES = {
    name: _load_json_env(f"KG_ABLATION_{name}_BACKENDS_JSON", [])
    for name in ABLATION_EXPERIMENTS
}

# ============================================================
# 在线多视图融合
# ============================================================

# simple_rrf：简化加权 RRF（默认）；legacy：旧质量/覆盖/优先级融合。
FUSION_MODE = os.getenv("KG_FUSION_MODE", "simple_rrf").strip().lower()
FUSION_RRF_K = int(os.getenv("KG_FUSION_RRF_K", "60"))
FUSION_CONSENSUS_STEP = float(os.getenv("KG_FUSION_CONSENSUS_STEP", "0.0"))
FUSION_CONSENSUS_CAP = float(os.getenv("KG_FUSION_CONSENSUS_CAP", "0.0"))
FUSION_VIEW_WEIGHTS = _load_json_env(
    "KG_FUSION_VIEW_WEIGHTS_JSON",
    {
        "vector_view": 1.0,
        "entity_constraint_view": 1.0,
        # 由随包 1000 条历史 Top-10 排名的验证集搜索得到；建议用 Top-50 重验。
        "relation_view": 0.5,
        # 路径视图：实体锚定受限多跳（views/step_06_path_view.py）。
        # 2026-10-05 1000 题：在「约束软化」K 上已无增量（VK 0.6901 vs VKP 0.6814，
        # ΔnDCG@10 -0.0087）；旧 w=0.1 的最优结论是在旧硬 gate K 上标定的，已失效。
        # 2026-10-08 换用 CSP 约束守恒路径搜索后重扫权重，1000 题在 w=0.04 取最优
        # （VKP nDCG@10 0.6968 vs VK 0.6927），故默认 0.04，与论文口径一致。
        "path_view": 0.04,
        # 图证据视图：实体约束 + 关系谓词合并（views/step_04_05_kg_evidence_view.py）。
        # 初值 1.0（与原 entity 视图一致），待 200 题 A/B 后标定。
        "kg_view": 1.0,
    },
)

# glm-4.7 的归一化判断不需要深度思考，默认关闭以降低首包等待时间。
# 使用不支持 thinking 参数的其他供应商时，可设为空字符串：export KG_THINKING_TYPE=""
KG_THINKING_TYPE = os.getenv("KG_THINKING_TYPE", "disabled").strip().lower()
# 多后端调度方式：failover（默认，只用活动后端，挂了才切）/ round_robin（把请求均摊到多个 key）。
# 同模型配了多个 key 想提速时：export KG_LLM_ROUTING=round_robin
KG_LLM_ROUTING = os.getenv("KG_LLM_ROUTING", "failover").strip().lower()
KG_LLM_LOG_REQUESTS = os.getenv("KG_LLM_LOG_REQUESTS", "1") != "0"

USE_RESPONSE_FORMAT = os.getenv("KG_USE_RESPONSE_FORMAT", "1") != "0"

# ============================================================
# Chunk 策略
# ============================================================

MIN_CHARS = int(os.getenv("KG_MIN_CHARS", "300"))
TARGET_CHARS = int(os.getenv("KG_TARGET_CHARS", "900"))
MAX_CHARS = int(os.getenv("KG_MAX_CHARS", "1200"))
HARD_MAX_CHARS = int(os.getenv("KG_HARD_MAX_CHARS", "1500"))

# ============================================================
# Neo4j
# ============================================================

NEO4J_URI = os.getenv("KG_NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("KG_NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("KG_NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("KG_NEO4J_DATABASE", "neo4j")

# 用户要求：图数据库已有数据，先删除再入库。
# 默认为 True；运行 13_import_neo4j_clear_then_import.py 时可加 --no-clear 禁用。
CLEAR_NEO4J_BEFORE_IMPORT = os.getenv("KG_CLEAR_NEO4J_BEFORE_IMPORT", "1") != "0"

NEO4J_BATCH_SIZE = int(os.getenv("KG_NEO4J_BATCH_SIZE", "500"))

# ============================================================
# Milvus / Embedding
# ============================================================

# Keep Milvus collection naming centralized.  Other scripts should import this
# value instead of carrying their own hard-coded default.
MILVUS_URI = os.getenv("KG_MILVUS_URI", str(PROJECT_ROOT / "data" / "milvus.db"))
MILVUS_COLLECTION_NAME = os.getenv("KG_MILVUS_COLLECTION", "chunks_v714")

# ------------------------------------------------------------
# Embedding 后端（统一到 bge-m3）
# ------------------------------------------------------------
# 默认走本地常驻 bge-m3 服务（OpenAI 兼容 /v1/embeddings，默认 127.0.0.1:8001），
# 保证 离线建库(14) / HAC 聚类(09) / 问答构建(QA builder) / 在线检索(online) 四方
# 使用完全相同的模型、pooling、归一化与查询前缀。
#
# 设 KG_EMBED_BACKEND=local 可回退到改造前的本地 transformers 加载方式
# （此时仍使用 BGE_MODEL_PATH 指向的本地模型，行为与改造前一致）。
EMBED_BACKEND = os.getenv("KG_EMBED_BACKEND", "service").strip().lower()
if EMBED_BACKEND not in {"service", "local"}:
    raise ValueError(f"不支持的 KG_EMBED_BACKEND={EMBED_BACKEND}，可选：service / local")

EMBED_SERVICE_URL = os.getenv("KG_EMBED_SERVICE_URL", "http://127.0.0.1:8001/v1/embeddings")
EMBED_SERVICE_MODEL = os.getenv("KG_EMBED_SERVICE_MODEL", "bge-m3")
EMBED_SERVICE_BATCH_SIZE = int(os.getenv("KG_EMBED_SERVICE_BATCH_SIZE", "32"))
EMBED_SERVICE_TIMEOUT = float(os.getenv("KG_EMBED_SERVICE_TIMEOUT", "120"))
EMBED_SERVICE_RETRIES = int(os.getenv("KG_EMBED_SERVICE_RETRIES", "3"))
EMBED_SERVICE_RETRY_SLEEP = float(os.getenv("KG_EMBED_SERVICE_RETRY_SLEEP", "1.5"))
# bge-m3 dense 向量维度；加载首条向量时自检，避免维度不一致静默写坏 Milvus。
EMBED_EXPECTED_DIM = int(os.getenv("KG_EMBED_EXPECTED_DIM", "1024"))

# local 回退后端使用（service 后端不使用该路径）。
BGE_MODEL_PATH = os.getenv("KG_BGE_MODEL_PATH", str(PROJECT_ROOT / "models" / "bge-large-zh"))
EMBED_MAX_LENGTH = int(os.getenv("KG_EMBED_MAX_LENGTH", "512"))

# Offline import and online retrieval must use the same pooling strategy.
# 仅 local 后端生效；service 后端的 pooling 由 bge-m3 服务自己决定（dense 已归一化）。
# Supported values: cls / mean.
EMBED_POOLING = os.getenv("KG_EMBED_POOLING", "cls").strip().lower()

# 在线检索的进程内 embedding LRU 缓存条目数（0 = 关闭）。
# 缓存命中的向量与重算完全一致，只省掉重复的前向，不改任何打分/排序。
EMBED_CACHE_SIZE = int(os.getenv("KG_EMBED_CACHE_SIZE", "20000"))

# Query-side instruction.  Kept configurable; pooling/model/tokenizer still come
# from the same shared encoder implementation.
#
# bge-m3 官方用法是 query / passage 同分布、不加 instruction 前缀；给多语种模型
# 加中文指令会把查询向量带偏。因此 service 后端默认不加前缀；local 后端
# （bge-large-zh）保持改造前的中文前缀，避免影响旧向量。
# 显式设置 KG_EMBED_QUERY_PREFIX 时该值对所有语言/后端生效。
_EMBED_QUERY_PREFIX_EXPLICIT = os.getenv("KG_EMBED_QUERY_PREFIX")
_LEGACY_QUERY_PREFIX_ZH = "为农业病虫害知识库问答检索生成语义表示："
_SERVICE_DEFAULT_QUERY_PREFIX_ZH = ""
EMBED_QUERY_PREFIX_ZH = os.getenv(
    "KG_EMBED_QUERY_PREFIX_ZH",
    _SERVICE_DEFAULT_QUERY_PREFIX_ZH if EMBED_BACKEND == "service" else _LEGACY_QUERY_PREFIX_ZH,
)
EMBED_QUERY_PREFIX_EN = os.getenv("KG_EMBED_QUERY_PREFIX_EN", "")
EMBED_QUERY_PREFIX_BY_LANG = {"zh": EMBED_QUERY_PREFIX_ZH, "en": EMBED_QUERY_PREFIX_EN}
# 兼容旧用法：默认值等于中文前缀。
EMBED_QUERY_PREFIX = (
    _EMBED_QUERY_PREFIX_EXPLICIT if _EMBED_QUERY_PREFIX_EXPLICIT is not None else EMBED_QUERY_PREFIX_ZH
)


def query_prefix_for_lang(lang: Optional[str] = None) -> str:
    """按语言返回查询前缀。

    显式设置了 ``KG_EMBED_QUERY_PREFIX`` 时优先；否则按语言取默认值，
    未知语言回退中文前缀（即改造前的行为）。
    """
    if _EMBED_QUERY_PREFIX_EXPLICIT is not None:
        return _EMBED_QUERY_PREFIX_EXPLICIT
    return EMBED_QUERY_PREFIX_BY_LANG.get((lang or "").strip().lower(), EMBED_QUERY_PREFIX_ZH)

# ============================================================
# 事件类型
# ============================================================
# 事件类型来自离线抽取 profile（kg_clean/extraction_profile.py）：
#   agri   -> 七类作物病害事件
#   public -> 单一通用类型 general_knowledge
# 领域由 KG_DOMAIN_PROFILE 显式指定，切换需在 import 本模块之前设置。
EVENT_TYPES = [dict(x) for x in extraction_active_profile().event_types]
