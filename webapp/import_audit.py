from __future__ import annotations

import fcntl
import json
import math
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple


class SlidingWindowLimiter:
    """Process-local sliding-window limiter for low-volume admin operations."""

    def __init__(self, *, limit: int, window_seconds: int, max_keys: int = 5000):
        self.limit = max(0, int(limit))
        self.window_seconds = max(1, int(window_seconds))
        self.max_keys = max(100, int(max_keys))
        self._events: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, key: str, *, now: Optional[float] = None) -> Tuple[bool, int]:
        if self.limit <= 0:
            return True, 0
        current = float(time.time() if now is None else now)
        cutoff = current - self.window_seconds
        normalized = str(key or "unknown")[:240]
        with self._lock:
            queue = self._events[normalized]
            while queue and queue[0] <= cutoff:
                queue.popleft()
            if len(queue) >= self.limit:
                retry_after = max(1, int(math.ceil(queue[0] + self.window_seconds - current)))
                return False, retry_after
            queue.append(current)
            if len(self._events) > self.max_keys:
                stale = [name for name, events in self._events.items() if not events]
                for name in stale[: max(1, len(stale) // 2)]:
                    self._events.pop(name, None)
            return True, 0


class ImportAuditLog:
    """Append-only JSONL audit log shared safely by local worker processes."""

    def __init__(self, path: Path | str):
        self.path = Path(path).expanduser().resolve()
        self._lock = threading.Lock()

    def append(self, event: Dict[str, Any]) -> Dict[str, Any]:
        record = {
            "at": time.strftime("%Y-%m-%d %H:%M:%S"),
            **event,
        }
        sanitized = {
            str(key): self._clean(value)
            for key, value in record.items()
            if value is not None
        }
        line = json.dumps(sanitized, ensure_ascii=False, separators=(",", ":")) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            descriptor = os.open(
                self.path,
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                0o600,
            )
            with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    handle.write(line)
                    handle.flush()
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return sanitized

    def tail(self, limit: int = 50) -> List[Dict[str, Any]]:
        if not self.path.is_file():
            return []
        bounded = max(1, min(int(limit), 500))
        with self._lock:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        items: List[Dict[str, Any]] = []
        for line in lines[-bounded:]:
            try:
                item = json.loads(line)
            except (TypeError, ValueError):
                continue
            if isinstance(item, dict):
                items.append(item)
        return items

    @staticmethod
    def _clean(value: Any) -> Any:
        if isinstance(value, bool) or isinstance(value, (int, float)):
            return value
        if isinstance(value, (list, tuple)):
            return [ImportAuditLog._clean(item) for item in value[:20]]
        text = str(value)
        return text[:1000]
