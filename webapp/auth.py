from __future__ import annotations

import base64
import hashlib
import hmac
from typing import Any, Dict, List, Optional, Tuple


PBKDF2_ITERATIONS = 310000

_ACCOUNT_RECORDS: Dict[str, Dict[str, Any]] = {
    "guest01": {
        "username": "guest01",
        "display_name": "游客体验账户",
        "role": "user",
        "role_label": "游客",
        "password_hash": "pbkdf2_sha256$310000$HrbojxlFNVOZYNmmwuMC6Q$cIcIOlqtekGJ8jUFYChcJe1jtD_hkSsDACYLX62-SiU",
    },
    "admin01": {
        "username": "admin01",
        "display_name": "管理员体验账户",
        "role": "admin",
        "role_label": "管理员",
        "password_hash": "pbkdf2_sha256$310000$EBwIq1SRl3Xm3szlyRhfmg$YysKWoNu3cRzBm14KZKBNhUQ3EK_0nWFn7-68I36TEo",
    },
    "superadmin01": {
        "username": "superadmin01",
        "display_name": "超级管理员账户",
        "role": "superadmin",
        "role_label": "超级管理员",
        "password_hash": "pbkdf2_sha256$310000$HvVVtU9ohUWR4dyu6i6ghQ$NEYU87jafV2v0HAH-ApND1YBppBQ1r-HyuCJakdnd3c",
    },
}

_DUMMY_HASH = (
    "pbkdf2_sha256$310000$MDEyMzQ1Njc4OWFiY2RlZg$"
    "xT8wJ0E9fJg2cH3x0vQhBz6lT9rJm7mKx2nZ3P5d8aE"
)


def _b64decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations_text, salt_text, digest_text = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iterations_text)
        salt = _b64decode(salt_text)
        expected = _b64decode(digest_text)
        actual = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            iterations,
        )
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def normalize_username(username: str) -> str:
    return str(username or "").strip().casefold()


def public_account(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "username": record["username"],
        "display_name": record["display_name"],
        "role": record["role"],
        "role_label": record["role_label"],
    }


def list_public_accounts() -> List[Dict[str, Any]]:
    return [public_account(record) for record in _ACCOUNT_RECORDS.values()]


def get_public_account(username: str) -> Optional[Dict[str, Any]]:
    normalized = normalize_username(username)
    if not normalized:
        return None
    record = _ACCOUNT_RECORDS.get(normalized)
    return public_account(record) if record else None


def get_experience_account(role: str) -> Optional[Dict[str, Any]]:
    for record in _ACCOUNT_RECORDS.values():
        if record.get("role") == role:
            return public_account(record)
    return None


def authenticate_account(
    username: str,
    password: str,
    role: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    normalized = normalize_username(username)
    record = _ACCOUNT_RECORDS.get(normalized)
    encoded = record["password_hash"] if record else _DUMMY_HASH
    password_ok = verify_password(str(password or ""), encoded)
    if not record or not password_ok:
        return None, "invalid"
    if role and record["role"] != role:
        return None, "role_mismatch"
    return public_account(record), "ok"
