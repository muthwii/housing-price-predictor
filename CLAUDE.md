# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A class assignment: a house price regression pipeline using Airflow, MLflow and FastAPI. `README.md` has setup, run commands and the layout. Not a git repository, and there are no tests or linters.

The parent directory's `CLAUDE.md` describes the sibling Chicago crimes exercise, not this project.

## Architecture

- Two Python 3.12 virtualenvs: `.venv` (MLflow, scikit-learn, FastAPI) and `.venv-airflow` (Airflow only). The DAG shells out to `.venv/bin/python` with `BashOperator`, so DAG code must not import ML libraries.
- `src/common.py` holds the feature list, MLflow locations and model name/alias shared by training, selection and the API.
- `search_space.json` drives the DAG: one training task per entry. `select_best.py` only compares runs tagged with the current `pipeline_run_id`, and fails if there are fewer than the number of entries.
- Categorical encoding and the log-price transform live inside the logged model, so `api/main.py` passes raw values. Changing features means updating both `common.py` and the `House` schema.
- The API loads `house-price-model@champion` at startup; restart it after retraining.
- The API runs on port 8001 because the user's Django dev server uses 8000.

## Running one step without Airflow

```bash
.venv/bin/python src/prepare_data.py
.venv/bin/python src/train.py --config gb_baseline
.venv/bin/python src/select_best.py   # needs every config trained under the same --pipeline-run-id
```

The system Python is 3.14, and the PySpark pipx venv in the parent `CLAUDE.md` is broken by that upgrade; this project does not use it.

## Dataset

`house_prices.csv` has 21,613 sales rows and 21 columns, with a header and no empty values. Sale dates run from May 2014 to May 2015. `price` is the natural target variable.

- `date` is a string like `20141013T000000` (format `yyyyMMdd'T'HHmmss`).
- `waterfront` is `Y`/`N` and `condition` is ordinal text (`Poor` < `Fair` < `Average` < `Good` < `Very Good`), so both need encoding before modelling. `view` (0–4) and `grade` (1–13) are already numeric.
- `id` is not unique (21,436 distinct values), so don't use it as a row key.
- `zipcode` is a categorical code despite being numeric.
- `yr_renovated = 0` means never renovated, not year zero.
- `sqft_living` always equals `sqft_above + sqft_basement`, so using all three as features is collinear.
- Suspect values: one row has 33 bedrooms, 13 rows have 0 bedrooms, and some have 0 bathrooms.

A `.~lock.house_prices.csv#` file means the CSV is open in LibreOffice; saving from there can reformat values.
