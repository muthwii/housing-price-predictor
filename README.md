# House Price Prediction: Airflow + MLflow + FastAPI

An end-to-end pipeline that tunes house price models, tracks every run in MLflow,
registers the best one and serves it over a REST API.

```
Airflow DAG:  prepare_data ──> train_* (5 configs, one MLflow run each) ──> select_best_model
                                                                                  │
                               FastAPI POST /predict <── MLflow Model Registry (@champion)
```

## Dataset

[House Sales in King County, USA](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction)
(`house_prices.csv`): 21,613 sales from May 2014 to May 2015. The target is `price`.
Rows with 0 bedrooms, 0 bathrooms or 33 bedrooms are dropped. The 70/15/15
train/validation/test split is grouped by house `id`, so repeat sales cannot leak between sets.

## Setup

Requires Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

python3.12 -m venv .venv-airflow
.venv-airflow/bin/pip install -r requirements-airflow.txt \
  --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.1.3/constraints-3.12.txt
```

## Run

Start each server in its own terminal:

```bash
./scripts/start_mlflow.sh     # http://127.0.0.1:5000
./scripts/start_airflow.sh    # http://127.0.0.1:8080
```

In the Airflow UI, open `house_price_pipeline`, unpause it and click **Trigger**.
When all tasks are green, start the API:

```bash
./scripts/start_api.sh        # http://127.0.0.1:8001/docs
```

The API loads the model at startup, so restart it after a new pipeline run.

## Hyperparameter search space

Defined in `search_space.json`. Adding an entry adds a task to the DAG.

| Run | Model | n_estimators | max_depth | learning_rate | Val RMSE | Val R² |
|---|---|---|---|---|---|---|
| **gb_slow_deep** | Gradient boosting | 500 | 5 | 0.05 | **122,065** | **0.897** |
| gb_fast_deep | Gradient boosting | 300 | 6 | 0.10 | 125,406 | 0.891 |
| gb_baseline | Gradient boosting | 100 | 3 | 0.10 | 142,219 | 0.860 |
| rf_deep | Random forest | 200 | 20 | n/a | 146,570 | 0.851 |
| rf_shallow | Random forest | 100 | 8 | n/a | 162,885 | 0.816 |

The best model is chosen by lowest validation RMSE. On the held-out test set it scores
RMSE 120,931, MAE 65,927 and R² 0.889.

## API

`POST http://127.0.0.1:8001/predict`

`example_request.json` is a made-up house that is not in the dataset:

```bash
curl -X POST http://127.0.0.1:8001/predict \
  -H 'Content-Type: application/json' -d @example_request.json
```

```json
{"predicted_price": 828671.92, "model_name": "house-price-model", "model_version": "1", "run_name": "gb_slow_deep"}
```

## Layout

| Path | Purpose |
|---|---|
| `dags/house_price_pipeline.py` | Airflow DAG |
| `src/prepare_data.py` | Cleaning and splitting |
| `src/train.py` | Trains one configuration and logs it to MLflow |
| `src/select_best.py` | Picks the best run and registers it |
| `api/main.py` | FastAPI app |
