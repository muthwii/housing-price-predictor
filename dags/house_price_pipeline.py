"""Airflow DAG: prepare data -> train every configuration -> select and register the best."""
import json
from datetime import datetime
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

ROOT = Path(__file__).resolve().parents[1]
# The ML libraries live in their own virtualenv, separate from Airflow's.
PYTHON = ROOT / ".venv" / "bin" / "python"
SEARCH_SPACE = json.loads((ROOT / "search_space.json").read_text())


def script(task_id, command):
    return BashOperator(
        task_id=task_id,
        bash_command=f'"{PYTHON}" {command}',
        cwd=str(ROOT),
        env={"PIPELINE_RUN_ID": "{{ run_id }}"},
        append_env=True,
    )


with DAG(
    dag_id="house_price_pipeline",
    description="Hyperparameter search, model selection and registration for house prices",
    start_date=datetime(2026, 1, 1),
    schedule=None,  # triggered manually
    catchup=False,
    max_active_tasks=2,
    tags=["mlflow", "house-prices"],
) as dag:
    prepare = script("prepare_data", "src/prepare_data.py")

    training = [
        script(f"train_{name}",
               f'src/train.py --config {name} --pipeline-run-id "$PIPELINE_RUN_ID"')
        for name in SEARCH_SPACE
    ]

    select = script("select_best_model",
                    'src/select_best.py --pipeline-run-id "$PIPELINE_RUN_ID"')

    prepare >> training >> select
