#!/bin/bash
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${ADAN_WEB_PYTHON:-$REPO/../miniconda3/envs/trading_env/bin/python}"
export PYTHONPATH="$REPO/src:$REPO/web/backend${PYTHONPATH:+:$PYTHONPATH}"
export ADAN_OBSERVABILITY_READONLY=1
export ADAN_ALLOW_PROXIED_READONLY=1

cd "$REPO"
exec "$PYTHON" -m uvicorn app.main:app --host 127.0.0.1 --port "${ADAN_WEB_PORT:-8770}" --proxy-headers --forwarded-allow-ips="*"