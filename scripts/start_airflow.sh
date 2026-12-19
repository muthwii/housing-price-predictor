#!/usr/bin/env bash
# Airflow UI on http://127.0.0.1:8080 (local use only: login is disabled).
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export AIRFLOW_HOME="$ROOT/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$ROOT/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_ALL_ADMINS=True
export AIRFLOW__API__HOST=127.0.0.1
export PATH="$ROOT/.venv-airflow/bin:$PATH"
exec airflow standalone
