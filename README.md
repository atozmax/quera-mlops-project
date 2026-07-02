# Olist Late Delivery Prediction — MLOps Project

This repository implements an MLOps workflow for predicting whether an Olist order will be delivered after its estimated delivery date.

## Runtime compatibility

Use Python 3.12. The dependency set uses:

- `xgboost==2.1.4`
- `flaml[automl]==2.6.0`
- `mlflow==2.20.3`
- `scikit-learn==1.6.1`

XGBoost 2.1.4 is kept below version 3 for FLAML compatibility, and scikit-learn 1.6.1 matches the model artifacts used by the MLflow and FastAPI workflow.

## Project structure

```text
.
├── app/                              # FastAPI inference service
├── configs/modeling.yaml             # Feature contract and model parameters
├── notebooks/
│   ├── 01_etl_pipeline.ipynb
│   ├── 02_00_training_baseline_model_classic_models.ipynb
│   ├── 02_01_training_baseline_model_dnn.ipynb
│   └── 03_mlflow_training_and_registry.ipynb
├── olist_mlops_config/               # Shared YAML configuration loader
├── payloads/                         # API request examples
├── scripts/
│   ├── mlflow_pipeline/              # Reusable data, training, and tracking code
│   ├── train_model.py                # XGBoost deployment candidate
│   ├── train_random_forest.py        # Second model from notebook 02
│   ├── train_candidate_models.py     # Train both models on the same split
│   ├── register_model.py             # Register XGBoost and preprocessor
│   └── run_mlflow_pipeline.py
├── sql/                              # PostgreSQL staging and feature SQL
├── tests/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── requirements-api.txt
```

## Configuration

### `.env`

Create the local file:

```powershell
Copy-Item .env.example .env
```

The following values are environment-specific and stay outside Git:

```env
QBC12_DB_HOST=localhost
QBC12_DB_PORT=32112
QBC12_DB_NAME=qbc12_mlops_group08
QBC12_DB_USER=qbc12_group08
QBC12_DB_PASSWORD=your_password_here

MLFLOW_URL=http://185.50.38.163:33014
MLFLOW_USER=your_mlflow_username
MLFLOW_PASSWORD=your_mlflow_password
EXPERIMENT_NAME=test_experiment

MLFLOW_MODEL_NAME=xgboost_oversample_only_v0
MLFLOW_MODEL_VERSION=latest
MLFLOW_PREPROCESSOR_MODEL_NAME=column_transformer_v0
MLFLOW_BASELINE_MODEL_NAME=random_forest_oversample_v0
PREDICTION_THRESHOLD=0.5
```

Do not commit `.env`.

### `configs/modeling.yaml`

The committed YAML file contains reproducible behavior:

- final feature table and dataset version
- entity, target, and split-time columns
- numeric and categorical feature lists
- split strategy and seed
- XGBoost parameters
- Random Forest baseline parameters from notebook 02
- MLflow artifact paths
- serving labels

## Installation

```powershell
conda env create -f environment.yml
conda activate mlops312
```

Or install into an existing Python 3.12 environment:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the environment:

```powershell
python -c "import sklearn, xgboost, flaml, mlflow, fastapi, yaml; print('Environment OK')"
```

## Data source

The final feature table is:

```sql
features.order_late_features_v0
```

The target is `is_late`, where `1` means the actual delivery date is later than the estimated delivery date.

## Model candidates

The project now logs two genuinely different model families to the same MLflow experiment.

### Random Forest baseline

The second model is reproduced from notebook 02, Experiment 7:

- `RandomForestClassifier`
- `RandomOverSampler`
- `n_estimators=400`
- `min_samples_leaf=5`
- identical feature contract and train/test split to XGBoost

Run only the baseline:

```powershell
python scripts/train_random_forest.py
```

The complete fitted inference pipeline is logged under `model`, including preprocessing and the Random Forest classifier.

### XGBoost deployment candidate

```powershell
python scripts/train_model.py
```

The XGBoost classifier and fitted preprocessor are logged as separate artifacts so the exact pair can be registered and loaded by FastAPI.

### Train and compare both candidates

```powershell
python scripts/train_candidate_models.py
```

This command loads and splits the dataset once, trains both models on the same partitions, creates two MLflow runs, and writes:

```text
artifacts/mlflow/model_comparison.json
artifacts/mlflow/model_comparison.csv
```

Both runs log:

- ROC-AUC
- PR-AUC
- precision
- recall
- F1
- confusion matrix
- ROC and precision-recall curves
- threshold analysis
- feature importance
- test predictions
- false-positive and false-negative error analysis
- model artifact
- dataset inputs and configuration

## Register the final XGBoost model

After training XGBoost:

```powershell
python scripts/register_model.py
```

Only the final XGBoost candidate is promoted to the Model Registry. The script registers both the classifier and its exact matching preprocessor, links their versions with model-version tags, assigns the configured alias, and performs a reload smoke test.

## FastAPI

Run the API:

```powershell
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /health`
- `GET /model-info`
- `POST /predict`
- `POST /predict-batch`
- `GET /metrics`

### Prediction request

Every request must contain an `order_id` plus the 21 model features. `order_id` is returned for traceability but is excluded from the model input.

```json
{
  "order_id": "order-001",
  "purchase_hour": 14,
  "purchase_day_of_week": 2,
  "purchase_month": 6,
  "is_weekend": 0,
  "approval_delay_hours": 2.5,
  "estimated_delivery_days": 12.0,
  "customer_state": "SP",
  "main_seller_state": "SP",
  "same_state": 1,
  "item_count": 1,
  "unique_product_count": 1,
  "seller_count": 1,
  "has_multiple_sellers": 0,
  "total_price": 120.5,
  "total_freight": 18.2,
  "freight_ratio": 0.15,
  "payment_count": 1,
  "max_payment_installments": 1,
  "main_product_category": "health_beauty",
  "total_weight_g": 450.0,
  "total_volume_cm3": 1200.0
}
```

### Prediction response

```json
{
  "order_id": "order-001",
  "prediction": 1,
  "prediction_label": "late",
  "late_delivery_probability": 0.71,
  "probability": 0.71,
  "risk_level": "high",
  "threshold": 0.5,
  "model_name": "xgboost_oversample_only_v0",
  "model_version": "3",
  "explanation": "The estimated late-delivery probability is 0.710, which is at or above the decision threshold of 0.500; the order is classified as high risk.",
  "recommended_action": "Prioritize this order for immediate seller follow-up and shipment intervention."
}
```

Risk levels are derived consistently from the active decision threshold:

- `low`: probability below half the threshold
- `medium`: probability between half the threshold and the threshold
- `high`: probability at or above the threshold

## Tests

```powershell
pytest -q
```

The tests cover:

- configuration-driven feature contracts
- XGBoost training
- Random Forest baseline training
- error-analysis artifacts
- complete operational prediction responses
- MLflow registration and exact classifier/preprocessor reload
- FastAPI model loading

## Docker

The API image installs the exact model-serving dependency versions, reads runtime values from `.env`, copies `configs/modeling.yaml`, and downloads the registered model artifacts from MLflow during startup.

```powershell
docker compose up --build
```

## Team scope

This branch covers:

- second model training and MLflow experiment logging
- final XGBoost registration and serving
- complete prediction response contract
- Docker-ready FastAPI service

Airflow orchestration, Prometheus-native metrics, and Grafana dashboards are handled separately by other project tasks.
