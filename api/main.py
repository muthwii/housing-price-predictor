"""FastAPI service that serves the champion model from the MLflow Model Registry."""
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import FEATURES, MODEL_ALIAS, MODEL_NAME, NUMERIC, setup_mlflow  # noqa: E402

state = {}

# A made-up house that does not appear anywhere in the dataset.
UNSEEN_HOUSE = {
    "bedrooms": 4, "bathrooms": 2.75, "sqft_living": 2345, "sqft_lot": 6123,
    "floors": 2, "waterfront": "N", "view": 1, "condition": "Good", "grade": 8,
    "sqft_above": 1815, "sqft_basement": 530, "yr_built": 1987, "yr_renovated": 0,
    "zipcode": 98115, "lat": 47.6841, "long": -122.2917,
    "sqft_living15": 2110, "sqft_lot15": 5987,
}


class House(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [UNSEEN_HOUSE]})

    bedrooms: int = Field(ge=1, le=15)
    bathrooms: float = Field(gt=0, le=10)
    sqft_living: int = Field(gt=0)
    sqft_lot: int = Field(gt=0)
    floors: float = Field(ge=1, le=4)
    waterfront: Literal["N", "Y"]
    view: int = Field(ge=0, le=4)
    condition: Literal["Poor", "Fair", "Average", "Good", "Very Good"]
    grade: int = Field(ge=1, le=13)
    sqft_above: int = Field(gt=0)
    sqft_basement: int = Field(ge=0)
    yr_built: int = Field(ge=1900, le=2015)
    yr_renovated: int = Field(ge=0, le=2015, description="0 if never renovated")
    zipcode: int
    lat: float = Field(ge=47, le=48)
    long: float = Field(ge=-123, le=-121)
    sqft_living15: int = Field(gt=0)
    sqft_lot15: int = Field(gt=0)


class Prediction(BaseModel):
    predicted_price: float
    model_name: str
    model_version: str
    run_name: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow = setup_mlflow()
    version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    state["model"] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version.version}")
    state["info"] = {
        "model_name": MODEL_NAME,
        "model_version": str(version.version),
        "run_name": version.tags.get("run_name", "unknown"),
    }
    yield
    state.clear()


app = FastAPI(title="House Price Prediction API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", **state["info"]}


@app.post("/predict", response_model=Prediction)
def predict(house: House):
    frame = pd.DataFrame([house.model_dump()])[FEATURES].astype({c: "float64" for c in NUMERIC})
    price = float(state["model"].predict(frame)[0])
    return Prediction(predicted_price=round(price, 2), **state["info"])
