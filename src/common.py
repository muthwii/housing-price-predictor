"""Settings shared by the training, selection and serving code."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "house_prices.csv"
PROCESSED_DIR = ROOT / "data"
SEARCH_SPACE = ROOT / "search_space.json"

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
ARTIFACT_ROOT = (ROOT / "mlartifacts").as_uri()
EXPERIMENT = "house-price-prediction"
MODEL_NAME = "house-price-model"
MODEL_ALIAS = "champion"
PRIMARY_METRIC = "val_rmse"  # lower is better

TARGET = "price"
CATEGORICAL = {
    "waterfront": ["N", "Y"],
    "condition": ["Poor", "Fair", "Average", "Good", "Very Good"],
}
NUMERIC = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "view", "grade",
    "sqft_above", "sqft_basement", "yr_built", "yr_renovated", "zipcode", "lat",
    "long", "sqft_living15", "sqft_lot15",
]
FEATURES = NUMERIC + list(CATEGORICAL)


def setup_mlflow():
    """Point MLflow at the local store and make sure the experiment exists."""
    import mlflow

    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACT_ROOT)
    mlflow.set_experiment(EXPERIMENT)
    return mlflow


def load_split(name):
    """Return (features, target) for the 'train', 'val' or 'test' split."""
    import pandas as pd

    df = pd.read_csv(PROCESSED_DIR / f"{name}.csv")
    return df[FEATURES].astype({c: "float64" for c in NUMERIC}), df[TARGET]
