#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared status helpers for service readiness and release manifests."""
from __future__ import annotations

from typing import Any, Dict, Iterable


STATUS_READY = "ready"
STATUS_DEGRADED = "degraded"
STATUS_BLOCKED = "blocked"
STATUS_CONFIGURED = "configured"

VALID_STATUSES = {
    STATUS_READY,
    STATUS_DEGRADED,
    STATUS_BLOCKED,
    STATUS_CONFIGURED,
}


def component(
    key: str,
    label: str,
    status: str,
    detail: str,
    *,
    required: bool = True,
    **extra: Any,
) -> Dict[str, Any]:
    """Build one normalized readiness component."""
    if status not in VALID_STATUSES:
        raise ValueError(f"unknown readiness status: {status}")
    payload: Dict[str, Any] = {
        "key": key,
        "label": label,
        "status": status,
        "required": bool(required),
        "detail": str(detail or ""),
    }
    payload.update(extra)
    return payload


def overall_status(components: Iterable[Dict[str, Any]]) -> str:
    """Return the aggregate status while ignoring optional component failures."""
    rows = list(components)
    required = [row for row in rows if row.get("required", True)]
    if any(row.get("status") == STATUS_BLOCKED for row in required):
        return STATUS_BLOCKED
    if any(row.get("status") == STATUS_DEGRADED for row in required):
        return STATUS_DEGRADED
    return STATUS_READY


def build_readiness(
    components: Iterable[Dict[str, Any]],
    *,
    checked_at: str,
    version: str = "",
    release_id: str | None = None,
) -> Dict[str, Any]:
    rows = list(components)
    counts = {status: 0 for status in sorted(VALID_STATUSES)}
    for row in rows:
        status = str(row.get("status") or "")
        if status in counts:
            counts[status] += 1
    status = overall_status(rows)
    blocking = [
        row["key"]
        for row in rows
        if row.get("required", True) and row.get("status") == STATUS_BLOCKED
    ]
    degraded = [
        row["key"]
        for row in rows
        if row.get("required", True) and row.get("status") == STATUS_DEGRADED
    ]
    return {
        "status": status,
        "checked_at": checked_at,
        "version": version,
        "release_id": release_id,
        "counts": counts,
        "blocking_components": blocking,
        "degraded_components": degraded,
        "components": rows,
    }


__all__ = [
    "STATUS_BLOCKED",
    "STATUS_CONFIGURED",
    "STATUS_DEGRADED",
    "STATUS_READY",
    "VALID_STATUSES",
    "build_readiness",
    "component",
    "overall_status",
]
