#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ -f "$ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
fi

HOST="${WEB_HOST:-0.0.0.0}"
PORT="${WEB_PORT:-8090}"

exec python -m uvicorn webapp.server:app --host "$HOST" --port "$PORT" --workers 1

