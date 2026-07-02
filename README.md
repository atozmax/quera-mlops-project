# Olist Late Delivery Prediction — MLOps Project

This repository provides a complete MLOps pipeline for predicting the risk that an Olist order will be delivered late.

The project is developed as a team project and will include ETL, model training, MLflow tracking, API serving, Airflow orchestration, and monitoring.

---

## Project Goal

The goal is to predict late delivery for Olist orders.

The target variable is:

```text
is_late = 1 if actual delivery date is later than estimated delivery date
is_late = 0 otherwise
```

The final feature table created in the ETL phase is stored in PostgreSQL as:

```sql
features.order_late_features_v0
```

<!-- ---

## Project Structure

```text
olist-late-delivery-mlops/
│
├── notebooks/
│   └── 01_etl_feature_building.ipynb
│
├── sql/
│   ├── 00_safe_casting_functions_v0.sql
│   ├── 01_build_staging_tables_v0.sql
│   ├── 02_build_order_target_v0.sql
│   ├── 03_order_time_features_v0.sql
│   ├── 04_customer_features_v0.sql
│   ├── 05_item_features_v0.sql
│   ├── 06_payment_features_v0.sql
│   ├── 07_product_features_v0.sql
│   ├── 08_seller_location_features_v0.sql
│   └── 09_build_final_features_v0.sql
│
├── scripts/
│   └── upload_raw_to_postgres.py
│
├── reports/
│   ├── raw_quality_audit_v0.json
│   └── final_data_contract_v0.json
│
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   └── features/
│       └── .gitkeep
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
``` -->

---

## Environment Setup

**Python version:** `3.12.12` (tested with the local `quera` conda environment).

Create a local `.env` file by copying `.env.example` and filling in the required values.

Do not commit `.env`, passwords, raw CSV files, or exported datasets.

Install requirements:

```bash
pip install -r requirements.txt
```

For the FastAPI serving app only (lighter install, also used by Docker):

```bash
pip install -r requirements-api.txt
```

---

## Phase 1 — ETL

Status: completed for version `v0`.

This phase builds the final feature table from the raw Olist CSV data.

Main steps:

1. Upload raw CSV files to PostgreSQL under the `raw` schema.
2. Create typed staging tables under the `staging` schema.
3. Create the target table under the `features` schema.
4. Build intermediate feature groups.
5. Create the final feature dataset:

```sql
features.order_late_features_v0
```

The final dataset has one row per delivered order.

It includes:

- target column: `is_late`
- selected order time features
- customer and seller location features
- item and shipment features
- reduced payment features
- product size/category features

The column `order_purchase_timestamp` is included only for train/validation/test splitting and must not be used as a model feature. For more details, refer to:

```text
reports/final_data_contract_v0.json
```

To check the final table:

```sql
SELECT COUNT(*)
FROM features.order_late_features_v0;
```

Expected row count is around:

```text
96,470 rows
```

---

## Phase 2 — Dataset Split and Model Training

Status: in progress.

Baseline training lives in:

```text
notebooks/02_00_training_baseline_model_classic_models.ipynb
```

This phase:

- creates train/test splits
- builds a reusable `ColumnTransformer` preprocessor
- trains baseline models (Random Forest and XGBoost variants)
- evaluates models with metrics suited to imbalanced classification

Suggested metrics:

```text
PR-AUC
ROC-AUC
Recall
Precision
F1-score
Confusion matrix
```

Accuracy alone should not be used because late orders are a minority class.

---

## Phase 3 — MLflow Experiment Tracking

Status: in progress.

This phase:

- logs model parameters, metrics, and artifacts to MLflow
- registers selected XGBoost pipelines in the Model Registry
- registers the fitted preprocessor as a standalone artifact

### Registered preprocessor

After fitting the `ColumnTransformer` on the training split, the notebook registers it to MLflow as:

```text
column_transformer_v0
```

The artifact is stored as a sklearn `Pipeline` with a single step named `preprocess`. The FastAPI service loads that step when the registered classifier is a bare estimator instead of a full sklearn pipeline.

---

## Phase 4 — API Serving

Status: available.

The FastAPI app lives under `app/` and loads models from the MLflow Model Registry on startup.

### Install API dependencies

From the project root:

```bash
pip install -r requirements-api.txt
```

### Configure environment

Copy `.env.example` to `.env` and set at least:

| Variable | Purpose | Example |
|---|---|---|
| `MLFLOW_URL` | MLflow tracking server | `http://185.50.38.163:33014` |
| `MLFLOW_USER` | MLflow username | `your_mlflow_username` |
| `MLFLOW_PASSWORD` | MLflow password | `your_mlflow_password` |
| `EXPERIMENT_NAME` | Experiment used during training | `qbc12_group08_olist_late_delivery_mlops` |
| `MLFLOW_MODEL_NAME` | Registered classifier name | `xgboost_oversample_only_v0` |
| `MLFLOW_MODEL_VERSION` | Model version or `latest` | `latest` |
| `MLFLOW_PREPROCESSOR_MODEL_NAME` | Registered preprocessor name | `column_transformer_v0` |
| `PREDICTION_THRESHOLD` | Probability cutoff for class `1` | `0.5` |

Optional:

| Variable | Purpose |
|---|---|
| `MLFLOW_RUN_ID` | Load a model directly from a run instead of the registry |

#### Load the preprocessor from MLflow

The API reads environment variables from the project-root `.env` file via `app/config.py`.

To load the separately registered preprocessor, set these MLflow variables in `.env`:

```bash
MLFLOW_URL=http://185.50.38.163:33014
MLFLOW_USER=your_mlflow_username
MLFLOW_PASSWORD=your_mlflow_password

MLFLOW_MODEL_NAME=xgboost_oversample_only_v0
MLFLOW_MODEL_VERSION=latest
MLFLOW_PREPROCESSOR_MODEL_NAME=column_transformer_v0
```

What each serving variable does:

- `MLFLOW_MODEL_NAME` — registered classifier to load for inference
- `MLFLOW_MODEL_VERSION` — classifier version, or `latest`
- `MLFLOW_PREPROCESSOR_MODEL_NAME` — registered preprocessor artifact name

The preprocessor is used when the loaded classifier is a bare estimator. In that case, the app fetches the latest version of `MLFLOW_PREPROCESSOR_MODEL_NAME` from the MLflow Model Registry and uses its `preprocess` step before prediction.

If your registered classifier is already a full sklearn pipeline with preprocessing inside it, the preprocessor env variable is not required for inference.

### Run the API with Uvicorn

From the project root:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Useful URLs after startup:

| URL | Purpose |
|---|---|
| `http://127.0.0.1:8000/docs` | Swagger UI (interactive FastAPI documentation) |
| `http://127.0.0.1:8000/redoc` | ReDoc API documentation |
| `http://127.0.0.1:8000/openapi.json` | OpenAPI schema JSON |
| `http://127.0.0.1:8000/health` | Service health check |
| `http://127.0.0.1:8000/model-info` | Loaded model metadata |

### How model loading works

On startup, `ModelService` in `app/model_loader.py`:

1. Loads the registered classifier from `MLFLOW_MODEL_NAME` / `MLFLOW_MODEL_VERSION`.
2. If the artifact is already a full sklearn `Pipeline`, it is used directly.
3. If the artifact is a bare classifier, the service loads the latest version of `MLFLOW_PREPROCESSOR_MODEL_NAME`, extracts the `preprocess` step, and wraps both in `ServingPipeline`.

That lets the API serve either:

- a full end-to-end sklearn pipeline, or
- a bare classifier plus the separately registered `column_transformer_v0` preprocessor.

### API endpoints

```text
GET  /
GET  /health
GET  /model-info
GET  /metrics
POST /predict
POST /predict-batch
```

`/predict` expects the 21 raw feature fields defined in `app/config.py`. The service applies preprocessing before inference when needed.

### Example payloads

Ready-to-use request bodies are in [`payloads/`](payloads/).

| File | Endpoint |
|---|---|
| [`payloads/predict.json`](payloads/predict.json) | `POST /predict` |
| [`payloads/predict-batch.json`](payloads/predict-batch.json) | `POST /predict-batch` |
| [`payloads/records.json`](payloads/records.json) | Raw JSON array of sample records |

Full documentation: [payloads/README.md](payloads/README.md)

Quick test:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d @payloads/predict.json

curl -X POST "http://127.0.0.1:8000/predict-batch" \
  -H "Content-Type: application/json" \
  -d @payloads/predict-batch.json
```

You can also try the same payloads from Swagger UI at `http://127.0.0.1:8000/docs`.

### Run with Docker

The container uses **Python 3.12.12** and installs only `requirements-api.txt`.

1. Ensure `.env` is configured (MLflow credentials, model names, preprocessor name).
2. Build and start:

```bash
docker compose up --build
```

Or with plain Docker:

```bash
docker build -t olist-late-delivery-api:latest .
docker run --rm -p 8000:8000 --env-file .env olist-late-delivery-api:latest
```

After startup:

| URL | Purpose |
|---|---|
| `http://127.0.0.1:8000/docs` | Swagger UI |
| `http://127.0.0.1:8000/health` | Health check |

Stop the stack:

```bash
docker compose down
```

---

## Phase 5 — Airflow Pipeline

Status: planned.

This phase will create an Airflow DAG with tasks such as:

```text
load_raw_data
build_features
train_model
register_model
api_smoke_test
```

The goal is to make the pipeline reproducible and schedulable.

---

## Phase 6 — Monitoring

Status: planned.

This phase will include:

- Prometheus metrics
- Grafana dashboard
- API request monitoring
- prediction monitoring

---

## Notes for Team Members

Please do not push directly to `main`.

Recommended workflow:

```bash
git checkout -b your-task-name
git add .
git commit -m "Your clear commit message"
git push -u origin your-task-name
```

Then open a pull request into `main`.

Do not commit:

```text
.env
raw CSV files
exported CSV or Parquet datasets
passwords
large model artifacts
```
