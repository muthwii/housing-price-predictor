#!/usr/bin/env bash
# Swagger UI on http://127.0.0.1:8001/docs  (override with PORT=8000)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec "$ROOT/.venv/bin/uvicorn" api.main:app --app-dir "$ROOT" --host 127.0.0.1 --port "${PORT:-8001}"
