# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from kg_clean import config as cfg

try:  # requests 在评测/建库环境都可用；不可用时退化为 urllib。
    import requests as _requests
except Exception:  # pragma: no cover - 仅极端环境触发
    _requests = None


def _compact_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\u3000", " ")
    return " ".join(text.split()).strip()


class BGEEncoder:
    """Shared BGE encoder for offline Milvus import and online vector queries.

    两个后端：

    * ``service``（默认）——调用常驻的 bge-m3 服务（``KG_EMBED_SERVICE_URL``），
      由服务端统一 模型 / pooling / 归一化，离线建库、HAC、QA 构建与在线检索
      共用同一套向量，避免任意一方口径不一致。
    * ``local``——保留改造前的本地 transformers 加载（沿用 ``KG_EMBED_POOLING``），
      用于回退与对照。

    不论哪个后端，输出都是 float32、L2 归一化，且缓存层完全一致。
    """

    def __init__(
        self,
        model_path: str | Path = "",
        *,
        max_length: Optional[int] = None,
        pooling: Optional[str] = None,
        device: str = "auto",
        verbose: bool = True,
        backend: Optional[str] = None,
    ):
        self.backend = (backend or cfg.EMBED_BACKEND or "service").strip().lower()
        if self.backend not in {"service", "local"}:
            raise ValueError(f"不支持的 embedding 后端：{self.backend}，可选：service / local")
        self.model_path = Path(model_path or cfg.BGE_MODEL_PATH).expanduser().resolve()
        self.max_length = int(max_length or cfg.EMBED_MAX_LENGTH)
        self.pooling = (pooling or cfg.EMBED_POOLING or "cls").strip().lower()
        if self.pooling not in {"cls", "mean"}:
            raise ValueError(f"Unsupported embedding pooling: {self.pooling}. Use 'cls' or 'mean'.")
        self.device_arg = device
        self.verbose = verbose
        self.tokenizer = None
        self.model = None
        self.device = None
        self.service_url = cfg.EMBED_SERVICE_URL
        self.service_model = cfg.EMBED_SERVICE_MODEL
        self.service_batch_size = int(cfg.EMBED_SERVICE_BATCH_SIZE)
        self.service_timeout = float(cfg.EMBED_SERVICE_TIMEOUT)
        self.service_retries = max(1, int(cfg.EMBED_SERVICE_RETRIES))
        self.service_retry_sleep = float(cfg.EMBED_SERVICE_RETRY_SLEEP)
        self._service_dim_checked = False
        self._service_session = None
        # 进程内 embedding LRU 缓存：只省重复前向，不改变任何向量取值。
        # 多线程评测时同一模型的 forward 也必须串行，因此共用一个锁。
        self._cache_size = int(os.getenv("KG_EMBED_CACHE_SIZE", str(cfg.EMBED_CACHE_SIZE)) or 0)
        self._cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self._inference_lock = threading.Lock()
        self._cache_lock = threading.Lock()

    # ------------------------------------------------------------------
    # service 后端
    # ------------------------------------------------------------------
    def _get_service_session(self):
        if _requests is None:
            return None
        if self._service_session is None:
            session = _requests.Session()
            adapter = _requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=16)
            session.mount("http://", adapter)
            session.mount("https://", adapter)
            self._service_session = session
        return self._service_session

    def _service_embed_batch(self, batch: List[str]) -> List[List[float]]:
        payload = {"input": batch, "model": self.service_model}
        last_error: Optional[Exception] = None
        for attempt in range(self.service_retries):
            try:
                session = self._get_service_session()
                if session is None:
                    raise RuntimeError("requests 不可用，无法调用 bge-m3 服务，请安装 requests 或改用 KG_EMBED_BACKEND=local")
                response = session.post(self.service_url, json=payload, timeout=self.service_timeout)
                response.raise_for_status()
                body = response.json()
                items = body.get("data") or []
                if len(items) != len(batch):
                    raise RuntimeError(
                        f"bge-m3 服务返回条数不匹配：期望 {len(batch)}，实际 {len(items)}"
                    )
                ordered = sorted(items, key=lambda item: int(item.get("index", 0)))
                return [list(map(float, item["embedding"])) for item in ordered]
            except Exception as exc:  # noqa: BLE001 - 需要重试所有网络/协议异常
                last_error = exc
                if attempt + 1 < self.service_retries:
                    if self.verbose:
                        print(f"[WARN] bge-m3 服务调用失败（第 {attempt + 1} 次），{self.service_retry_sleep}s 后重试：{exc}")
                    time.sleep(self.service_retry_sleep * (attempt + 1))
        raise RuntimeError(f"bge-m3 服务调用失败：{self.service_url} -> {last_error}") from last_error

    def _encode_service(
        self,
        texts: List[str],
        *,
        batch_size: int,
        show_progress: bool,
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype="float32")
        batch_size = max(1, int(batch_size or self.service_batch_size or 32))
        vectors: List[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            raw = self._service_embed_batch(batch)
            array = np.asarray(raw, dtype="float32")
            if array.ndim != 2 or array.shape[0] != len(batch):
                raise RuntimeError(f"bge-m3 服务返回向量形状异常：{array.shape}，期望 ({len(batch)}, dim)")
            if not self._service_dim_checked:
                if array.shape[1] != int(cfg.EMBED_EXPECTED_DIM):
                    raise RuntimeError(
                        f"bge-m3 向量维度 {array.shape[1]} != 期望 {cfg.EMBED_EXPECTED_DIM}；"
                        "若服务换了模型请同步设置 KG_EMBED_EXPECTED_DIM。"
                    )
                self._service_dim_checked = True
                if self.verbose:
                    print(f"[INFO] bge-m3 服务就绪：{self.service_url} model={self.service_model} dim={array.shape[1]}")
            # 服务端已做 L2 归一化；这里再归一化一次是幂等的，可防止服务行为变化。
            norms = np.linalg.norm(array, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vectors.append(array / norms)
            if show_progress and self.verbose:
                done = min(start + batch_size, len(texts))
                print(f"[INFO] 编码进度：{done}/{len(texts)}")
        return np.vstack(vectors).astype("float32", copy=False)

    def load(self) -> None:
        if self.backend == "service":
            if self.device is None:
                self.device = "service"
                if self.verbose:
                    print(f"[INFO] embedding 后端：bge-m3 服务 {self.service_url} model={self.service_model}")
            return

        if self.model is not None:
            return

        import torch
        from transformers import AutoModel, AutoTokenizer

        if not self.model_path.exists():
            raise FileNotFoundError(f"BGE 模型目录不存在：{self.model_path}")

        if self.device_arg == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.device_arg)

        if self.verbose:
            print(f"[INFO] 加载 BGE 模型：{self.model_path}")
            print(f"[INFO] 使用设备：{self.device}")
            print(f"[INFO] embedding pooling：{self.pooling}")

        start = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
        self.model = AutoModel.from_pretrained(str(self.model_path)).to(self.device)
        self.model.eval()

        if self.verbose:
            print(f"[OK] BGE 加载完成 elapsed={time.time() - start:.3f}s")

    def _pool(self, last_hidden_state, attention_mask):
        import torch

        if self.pooling == "cls":
            return last_hidden_state[:, 0]

        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = torch.sum(last_hidden_state * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
        prefix: str = "",
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode multiple texts to float32 vectors."""
        self.load()
        clean_texts = [_compact_text(t) for t in texts]
        if prefix:
            clean_texts = [prefix + t for t in clean_texts]

        if not clean_texts:
            return np.empty((0, 0), dtype="float32")
        batch_size = max(1, int(batch_size))

        # ---- 1) 先查缓存，只对未命中的文本做前向 ----
        order: List[Optional[np.ndarray]] = [None] * len(clean_texts)
        pending: List[str] = []
        pending_positions: "OrderedDict[str, List[int]]" = OrderedDict()
        if self._cache_size > 0:
            with self._cache_lock:
                for index, key in enumerate(clean_texts):
                    hit = self._cache.get(key)
                    if hit is not None:
                        self._cache.move_to_end(key)
                        self._cache_hits += 1
                        order[index] = hit
                    else:
                        if key not in pending_positions:
                            pending.append(key)
                        pending_positions.setdefault(key, []).append(index)
        else:
            pending = list(clean_texts)
            for index, key in enumerate(clean_texts):
                pending_positions.setdefault(key, []).append(index)

        if not pending:
            return np.vstack(order).astype("float32", copy=False)

        # ---- 2) 未命中文本编码（service 走 HTTP；local 串行 forward）----
        with self._inference_lock:
            if self.backend == "service":
                fresh = self._encode_service(
                    pending,
                    batch_size=batch_size,
                    show_progress=show_progress,
                )
            else:
                import torch

                vectors: List[np.ndarray] = []
                with torch.no_grad():
                    for start in range(0, len(pending), batch_size):
                        batch = pending[start:start + batch_size]
                        encoded = self.tokenizer(
                            batch,
                            padding=True,
                            truncation=True,
                            max_length=self.max_length,
                            return_tensors="pt",
                        )
                        encoded = {k: v.to(self.device) for k, v in encoded.items()}
                        output = self.model(**encoded)
                        pooled = self._pool(output.last_hidden_state, encoded["attention_mask"])
                        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                        vectors.append(pooled.detach().cpu().numpy().astype("float32"))

                        if show_progress and self.verbose:
                            done = min(start + batch_size, len(pending))
                            print(f"[INFO] 编码进度：{done}/{len(pending)}")

                fresh = np.vstack(vectors) if vectors else np.empty((0, 0), dtype="float32")
        fresh = np.asarray(fresh, dtype="float32")

        # ---- 3) 回填缓存并还原原始顺序 ----
        if self._cache_size > 0:
            with self._cache_lock:
                for offset, key in enumerate(pending):
                    vector = fresh[offset]
                    self._cache_misses += 1
                    self._cache[key] = vector
                    self._cache.move_to_end(key)
                    while len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)
        for offset, key in enumerate(pending):
            for position in pending_positions[key]:
                order[position] = fresh[offset]
        return np.vstack(order).astype("float32", copy=False)

    def embedding_cache_stats(self) -> Dict[str, int]:
        """进程内 embedding 缓存统计（评测/日志用）。"""
        with self._cache_lock:
            return {
                "size": len(self._cache),
                "max_size": self._cache_size,
                "hits": self._cache_hits,
                "misses": self._cache_misses,
            }

    def encode_query(
        self,
        text: str,
        *,
        prefix: Optional[str] = None,
        lang: Optional[str] = None,
    ) -> List[float]:
        """编码查询文本。

        ``prefix`` 显式给定则优先；否则按 ``lang`` 取该语言的查询前缀。
        ``lang=None`` 时行为与改造前一致（使用中文前缀）。
        """
        query_prefix = cfg.query_prefix_for_lang(lang) if prefix is None else prefix
        vectors = self.encode_texts([text], batch_size=1, prefix=query_prefix, show_progress=False)
        return vectors[0].astype("float32").tolist()
