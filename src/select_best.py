"""Pick the run with the lowest validation RMSE and register it as the champion."""
import argparse
import json

from common import (EXPERIMENT, MODEL_ALIAS, MODEL_NAME, PRIMARY_METRIC, ROOT,
                    SEARCH_SPACE, load_split, setup_mlflow)
from train import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline-run-id", default="manual")
    args = parser.parse_args()

    mlflow = setup_mlflow()
    client = mlflow.MlflowClient()

    # Only compare runs created by this pipeline execution.
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string=(f"tags.pipeline_run_id = '{args.pipeline_run_id}' "
                       "and attributes.status = 'FINISHED'"),
        order_by=[f"metrics.{PRIMARY_METRIC} ASC"],
    )
    expected = len(json.loads(SEARCH_SPACE.read_text()))
    if len(runs) < expected:
        raise RuntimeError(f"Expected {expected} finished runs, found {len(runs)}")

    print(runs[["tags.mlflow.runName", "metrics.val_rmse", "metrics.val_mae", "metrics.val_r2"]]
          .to_string(index=False))
    best = runs.iloc[0]
    run_id, run_name = best["run_id"], best["tags.mlflow.runName"]

    # The test set is only used once, on the winner.
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    X_test, y_test = load_split("test")
    test_metrics = evaluate(model, X_test, y_test, "test")
    for key, value in test_metrics.items():
        client.log_metric(run_id, key, value)
    client.set_tag(run_id, "best_model", "true")

    version = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME).version
    client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, version)
    client.set_model_version_tag(MODEL_NAME, version, "run_name", run_name)
    client.set_model_version_tag(MODEL_NAME, version, PRIMARY_METRIC, f"{best['metrics.val_rmse']:.2f}")

    summary = {
        "run_name": run_name,
        "run_id": run_id,
        "model_name": MODEL_NAME,
        "model_version": version,
        "val_rmse": best["metrics.val_rmse"],
        "val_r2": best["metrics.val_r2"],
        **test_metrics,
    }
    (ROOT / "best_model.json").write_text(json.dumps(summary, indent=2))
    print(f"\nBest model: {run_name} -> {MODEL_NAME} v{version} (@{MODEL_ALIAS})")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
