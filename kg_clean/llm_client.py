# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import re
import threading
import time
from typing import Any, Dict, List, Optional

import requests
from requests.adapters import HTTPAdapter

from . import config as cfg


_RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}
_THREAD_LOCAL = threading.local()
_ROUTER_LOCK = threading.Lock()
_ACTIVE_BACKEND_INDEX = 0
_DISABLED_BACKENDS: set[int] = set()
_LOGICAL_CALL_COUNT = 0
# 轮询游标：仅在 KG_LLM_ROUTING=round_robin 时使用，用于把请求均摊到多个 key。
_ROUND_ROBIN_CURSOR = 0
_RUNTIME_BACKENDS: Optional[List[Dict[str, str]]] = None
_RUNTIME_MAX_CALLS: Optional[int] = None


class LLMOutputParseError(ValueError):
    """模型返回内容无法解析成 JSON object。

    这是**单次请求的输出质量问题**，不是后端故障：换一次请求通常就能恢复。
    因此它必须可重试，且绝不能让路由层把后端标记为不可用
    （见 chat_json() 末尾对 backend_exc 的分类）。

    继承 ValueError 以兼容既有调用方 ``except ValueError`` 的写法。
    """


def _get_session() -> requests.Session:
    """
    每个线程复用一个 Session，避免每个 cluster 都重新建立 TCP/TLS 连接。
    线程内复用，兼容项目里的多线程抽取脚本。
    """
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=10,
            pool_maxsize=10,
            max_retries=0,  # 重试由本文件统一控制，避免重复重试。
        )
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        _THREAD_LOCAL.session = session
    return session


def _log(message: str) -> None:
    if getattr(cfg, "KG_LLM_LOG_REQUESTS", True):
        print(message, flush=True)


def _response_body(resp: requests.Response, max_chars: int = 1500) -> str:
    try:
        text = resp.text or ""
    except Exception:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


def _content_to_text(content: Any) -> str:
    """兼容 content 为字符串或 OpenAI 风格内容数组的情况。"""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                value = item.get("text")
                if value:
                    parts.append(str(value))
            elif item is not None:
                parts.append(str(item))
        return "".join(parts)

    return "" if content is None else str(content)


def _drop_explicitly_unsupported_optional_params(
    payload: Dict[str, Any],
    resp: requests.Response,
) -> list[str]:
    """
    只在 400 响应明确指出可选参数不支持时降级。
    不再把鉴权、限流、余额、服务异常等所有错误都误判为 JSON mode 不兼容。
    """
    if resp.status_code != 400:
        return []

    body = _response_body(resp).lower()
    removed: list[str] = []

    if "response_format" in payload:
        response_format_markers = (
            "response_format",
            "json_object",
            "json mode",
            "json_mode",
        )
        unsupported_markers = (
            "unsupported",
            "not support",
            "unknown",
            "invalid",
            "unrecognized",
            "不支持",
            "未知",
            "非法",
            "无效",
        )
        if (
            any(marker in body for marker in response_format_markers)
            and any(marker in body for marker in unsupported_markers)
        ):
            payload.pop("response_format", None)
            removed.append("response_format")

    if "thinking" in payload:
        thinking_markers = (
            "thinking",
            "reasoning",
            "思考",
            "推理",
        )
        unsupported_markers = (
            "unsupported",
            "not support",
            "unknown",
            "invalid",
            "unrecognized",
            "不支持",
            "未知",
            "非法",
            "无效",
        )
        if (
            any(marker in body for marker in thinking_markers)
            and any(marker in body for marker in unsupported_markers)
        ):
            payload.pop("thinking", None)
            removed.append("thinking")

    return removed


def extract_json_object(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        raise LLMOutputParseError("LLM 返回为空。")

    # 直接 JSON
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
        raise LLMOutputParseError("LLM 返回 JSON 不是 object。")
    except Exception:
        pass

    # 去 Markdown 包裹
    text2 = re.sub(r"^```(?:json)?", "", text, flags=re.I).strip()
    text2 = re.sub(r"```$", "", text2).strip()
    try:
        data = json.loads(text2)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    # 截取最外层 {}
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        data = json.loads(text[start:end + 1])
        if isinstance(data, dict):
            return data

    raise LLMOutputParseError(f"无法解析 LLM JSON：{text[:300]}")


def _normalize_backends(raw_backends: Any) -> List[Dict[str, str]]:
    backends: List[Dict[str, str]] = []
    if not isinstance(raw_backends, list):
        return backends
    for index, item in enumerate(raw_backends):
        if not isinstance(item, dict):
            continue
        api_url = str(item.get("api_url") or "").strip()
        api_key = str(item.get("api_key") or "").strip()
        model = str(item.get("model") or "").strip()
        if not (api_url and api_key and model):
            continue
        backends.append({
            "name": str(item.get("name") or f"backend_{index + 1}"),
            "api_url": api_url,
            "api_key": api_key,
            "model": model,
        })
    return backends


def configure_llm_runtime(
    *,
    backends: Optional[List[Dict[str, str]]] = None,
    max_calls: Optional[int] = None,
    reset: bool = False,
) -> None:
    """配置当前进程的模型路由和逻辑调用预算。不会输出 API key。"""
    global _RUNTIME_BACKENDS, _RUNTIME_MAX_CALLS
    global _ACTIVE_BACKEND_INDEX, _LOGICAL_CALL_COUNT
    with _ROUTER_LOCK:
        if backends is not None:
            normalized = _normalize_backends(backends)
            if not normalized:
                raise ValueError("LLM backends 为空或字段不完整。")
            _RUNTIME_BACKENDS = normalized
        if max_calls is not None:
            _RUNTIME_MAX_CALLS = max(0, int(max_calls))
        if reset or backends is not None:
            _ACTIVE_BACKEND_INDEX = 0
            _DISABLED_BACKENDS.clear()
        if reset:
            _LOGICAL_CALL_COUNT = 0


def get_llm_runtime_status() -> Dict[str, Any]:
    backends = _normalize_backends(
        _RUNTIME_BACKENDS if _RUNTIME_BACKENDS is not None else cfg.KG_LLM_BACKENDS
    )
    with _ROUTER_LOCK:
        active = _ACTIVE_BACKEND_INDEX
        return {
            "logical_calls": _LOGICAL_CALL_COUNT,
            "max_calls": _RUNTIME_MAX_CALLS if _RUNTIME_MAX_CALLS is not None else cfg.KG_MAX_LLM_CALLS,
            "active_backend": backends[active]["name"] if active < len(backends) else "",
            "disabled_backends": [
                backends[i]["name"] for i in sorted(_DISABLED_BACKENDS) if i < len(backends)
            ],
        }


def _claim_logical_call() -> int:
    global _LOGICAL_CALL_COUNT
    with _ROUTER_LOCK:
        max_calls = _RUNTIME_MAX_CALLS
        if max_calls is None:
            max_calls = max(0, int(getattr(cfg, "KG_MAX_LLM_CALLS", 0)))
        if max_calls and _LOGICAL_CALL_COUNT >= max_calls:
            raise RuntimeError(
                f"LLM 逻辑调用次数已达到上限：{_LOGICAL_CALL_COUNT}/{max_calls}"
            )
        _LOGICAL_CALL_COUNT += 1
        return _LOGICAL_CALL_COUNT


def _routing_mode() -> str:
    """后端调度方式。

    failover（默认）：只用当前活动后端，直到它被判定不可用才切下一个。历史行为，不变。
    round_robin：每次调用把起始后端往后挪一位，把请求均摊到多个 key（同模型多 key 提速）。
                 仍然保留 failover —— 某个 key 失败时会继续尝试列表里其余后端。
    """
    return str(getattr(cfg, "KG_LLM_ROUTING", "failover")).strip().lower() or "failover"


def _available_backend_indices(total: int) -> List[int]:
    global _ROUND_ROBIN_CURSOR
    with _ROUTER_LOCK:
        start = min(_ACTIVE_BACKEND_INDEX, total)
        candidates = [i for i in range(start, total) if i not in _DISABLED_BACKENDS]
        if not candidates:
            return candidates
        if _routing_mode() != "round_robin" or len(candidates) == 1:
            return candidates
        offset = _ROUND_ROBIN_CURSOR % len(candidates)
        _ROUND_ROBIN_CURSOR += 1
        return candidates[offset:] + candidates[:offset]


def _mark_backend_unavailable(index: int, total: int, reason: Exception) -> None:
    global _ACTIVE_BACKEND_INDEX
    with _ROUTER_LOCK:
        _DISABLED_BACKENDS.add(index)
        next_indices = [i for i in range(index + 1, total) if i not in _DISABLED_BACKENDS]
        _ACTIVE_BACKEND_INDEX = next_indices[0] if next_indices else total
    _log(
        f"[LLM-ROUTER] 后端已停用 index={index} "
        f"reason={type(reason).__name__}: {str(reason)[:300]}"
    )


def chat_json(
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
) -> Dict[str, Any]:
    logical_call_no = _claim_logical_call()
    backends = _normalize_backends(
        _RUNTIME_BACKENDS if _RUNTIME_BACKENDS is not None else cfg.KG_LLM_BACKENDS
    )
    if not backends:
        raise RuntimeError("未配置可用 LLM 后端，请设置 KG_LLM_BACKENDS_JSON 或 KG_API_KEY。")

    output_tokens = max_tokens or cfg.KG_MAX_TOKENS
    base_payload: Dict[str, Any] = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": cfg.KG_TEMPERATURE if temperature is None else temperature,
        "max_tokens": output_tokens,
    }
    if cfg.KG_TOP_P is not None:
        base_payload["top_p"] = cfg.KG_TOP_P
    if cfg.USE_RESPONSE_FORMAT:
        base_payload["response_format"] = {"type": "json_object"}
    thinking_type = str(getattr(cfg, "KG_THINKING_TYPE", "")).strip().lower()
    if thinking_type in {"enabled", "disabled", "auto"}:
        base_payload["thinking"] = {"type": thinking_type}

    connect_timeout = float(getattr(cfg, "KG_CONNECT_TIMEOUT", 10))
    read_timeout = float(cfg.KG_REQUEST_TIMEOUT)
    timeout = (connect_timeout, read_timeout)
    session = _get_session()
    last_exc: Exception | None = None

    backend_indices = _available_backend_indices(len(backends))
    if not backend_indices:
        raise RuntimeError("所有 LLM 后端均已被标记为不可用。")

    for backend_index in backend_indices:
        backend = backends[backend_index]
        retries = max(0, int(getattr(cfg, "KG_LLM_BACKEND_RETRIES", 0)))
        if len(backends) == 1:
            retries = max(0, int(cfg.KG_MAX_RETRIES))

        backend_exc: Exception | None = None
        for attempt in range(retries + 1):
            started = time.perf_counter()
            payload = dict(base_payload)
            payload["model"] = backend["model"]
            headers = {
                "Authorization": f"Bearer {backend['api_key']}",
                "Content-Type": "application/json",
            }
            _log(
                "[LLM] 开始请求 "
                f"logical_call={logical_call_no} "
                f"backend={backend['name']} "
                f"attempt={attempt + 1}/{retries + 1} "
                f"model={backend['model']} "
                f"prompt_chars={len(system_prompt) + len(user_prompt)} "
                f"max_tokens={output_tokens} timeout=({connect_timeout:g},{read_timeout:g})"
            )
            try:
                compatibility_round = 0
                while True:
                    resp = session.post(
                        backend["api_url"], headers=headers, json=payload, timeout=timeout
                    )
                    elapsed = time.perf_counter() - started
                    _log(f"[LLM] 收到响应 status={resp.status_code} elapsed={elapsed:.2f}s")
                    if resp.status_code < 400:
                        break
                    removed = _drop_explicitly_unsupported_optional_params(payload, resp)
                    if removed and compatibility_round < 2:
                        compatibility_round += 1
                        _log("[LLM] 移除不兼容可选参数后重试：" + ", ".join(removed))
                        continue
                    body = _response_body(resp)
                    error_message = f"LLM HTTP {resp.status_code}" + (f": {body}" if body else "")
                    if resp.status_code not in _RETRYABLE_STATUS_CODES:
                        raise RuntimeError(error_message)
                    resp.raise_for_status()

                data = resp.json()
                choices = data.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise ValueError(f"LLM 响应缺少 choices：{str(data)[:500]}")
                content = _content_to_text((choices[0].get("message") or {}).get("content"))
                result = extract_json_object(content)
                usage = data.get("usage") or {}
                usage_text = ""
                if isinstance(usage, dict) and usage:
                    usage_text = (
                        f" prompt_tokens={usage.get('prompt_tokens', '?')}"
                        f" completion_tokens={usage.get('completion_tokens', '?')}"
                        f" total_tokens={usage.get('total_tokens', '?')}"
                    )
                _log(
                    f"[LLM] 请求成功 backend={backend['name']} "
                    f"elapsed={time.perf_counter() - started:.2f}s{usage_text}"
                )
                return result
            except Exception as exc:
                backend_exc = exc
                last_exc = exc
                _log(
                    f"[LLM] 请求失败 backend={backend['name']} "
                    f"attempt={attempt + 1}/{retries + 1} "
                    f"elapsed={time.perf_counter() - started:.2f}s "
                    f"error={type(exc).__name__}: {exc}"
                )
                # 400/401/403/404 等确定性错误无需在同一后端重复等待。
                if isinstance(exc, RuntimeError):
                    break
                if attempt < retries:
                    sleep_seconds = float(cfg.KG_REQUEST_SLEEP_SECONDS) * (attempt + 1)
                    _log(f"[LLM] {sleep_seconds:g}s 后重试当前后端")
                    time.sleep(sleep_seconds)

        assert backend_exc is not None
        # 只有"后端本身不可用"的确定性故障才熔断（HTTP 4xx/认证/连接失败等）。
        # 模型输出不是合法 JSON 属于单次请求的偶发问题：换一次请求往往就好，
        # 若据此永久停用后端，会在只有一个后端时把整个抽取流程打死。
        if isinstance(backend_exc, (json.JSONDecodeError, LLMOutputParseError)):
            _log(
                f"[LLM-ROUTER] 模型输出非合法 JSON，保留后端可用 "
                f"({type(backend_exc).__name__}: {str(backend_exc)[:160]})"
            )
        else:
            _mark_backend_unavailable(backend_index, len(backends), backend_exc)
        if backend_index != backend_indices[-1]:
            _log("[LLM-ROUTER] 切换到下一个备用后端，本进程后续请求将继续使用该后端")

    raise RuntimeError(f"所有 LLM 后端请求失败：{last_exc}") from last_exc
