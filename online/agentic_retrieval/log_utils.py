from __future__ import annotations

from datetime import datetime
from typing import Any


def _short(value: Any, limit: int = 240) -> str:
    text = str(value)
    text = text.replace("\n", " ").replace("\r", " ")
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def log(verbose: bool, level: str, component: str, message: str, **fields: Any) -> None:
    """Print a compact structured log line when verbose=True."""
    if not verbose:
        return
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    suffix = ""
    clean_fields = {k: v for k, v in fields.items() if v is not None}
    if clean_fields:
        suffix = " | " + " ".join(f"{k}={_short(v)}" for k, v in clean_fields.items())
    print(f"[{ts}][{level}][{component}] {message}{suffix}")


def log_section(verbose: bool, component: str, title: str) -> None:
    if not verbose:
        return
    print("\n" + "=" * 88)
    log(True, "STEP", component, title)


def preview(value: Any, limit: int = 120) -> str:
    return _short(value, limit=limit)
