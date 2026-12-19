"""Train one hyperparameter combination and log it as one MLflow run."""
import argparse
import json

import numpy as np
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from common import CATEGORICAL, SEARCH_SPACE, load_split, setup_mlflow

MODELS = {
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
}


def build_model(model_type, params):
    """Encoding lives inside the model, so the API can send raw values."""
    encode = ColumnTransformer(
        [("categories", OrdinalEncoder(categories=list(CATEGORICAL.values())), list(CATEGORICAL))],
        remainder="passthrough",
    )
    extra = {"n_jobs": -1} if model_type == "random_forest" else {}
    regressor = MODELS[model_type](random_state=42, **params, **extra)
    pipeline = Pipeline([("encode", encode), ("regressor", regressor)])
    # Prices are right-skewed, so fit on log(price) and convert back on predict.
    return TransformedTargetRegressor(pipeline, func=np.log1p, inverse_func=np.expm1)


def evaluate(model, X, y, prefix):
    predictions = model.predict(X)
    return {
        f"{prefix}_rmse": float(np.sqrt(mean_squared_error(y, predictions))),
        f"{prefix}_mae": float(mean_absolute_error(y, predictions)),
        f"{prefix}_r2": float(r2_score(y, predictions)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="key in search_space.json")
    parser.add_argument("--pipeline-run-id", default="manual")
    args = parser.parse_args()
    config = json.loads(SEARCH_SPACE.read_text())[args.config]

    mlflow = setup_mlflow()
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")

    with mlflow.start_run(run_name=args.config):
        mlflow.set_tag("pipeline_run_id", args.pipeline_run_id)
        mlflow.log_params({"model_type": config["model_type"], **config["params"]})

        model = build_model(config["model_type"], config["params"]).fit(X_train, y_train)
        metrics = {**evaluate(model, X_train, y_train, "train"), **evaluate(model, X_val, y_val, "val")}
        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(X_val.head(), model.predict(X_val.head())),
            input_example=X_val.head(2),
            serialization_format="cloudpickle",
        )
        print(args.config, {k: round(v, 4) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
