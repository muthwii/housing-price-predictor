#!/usr/bin/env bash
# MLflow UI on http://127.0.0.1:5000
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec "$ROOT/.venv/bin/mlflow" server --backend-store-uri "sqlite:///$ROOT/mlflow.db" \
  --host 127.0.0.1 --port 5000
