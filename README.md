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

Create a local .env file by copying .env.example and filling in the required values.

Do not commit `.env`, passwords, raw CSV files, or exported datasets.

Install requirements:

```bash
pip install -r requirements.txt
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

Status: planned.

This phase will:

- create train/validation/test splits
- use `order_purchase_timestamp` for time-based splitting
- train at least two baseline models
- evaluate the models using suitable metrics for imbalanced classification
- save the selected model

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

Status: planned.

This phase will:

- log model parameters
- log metrics
- log artifacts
- register the best model
- track experiments in MLflow

---

## Phase 4 — API Serving

Status: planned.

This phase will create a FastAPI service with endpoints such as:

```text
/health
/model-info
/predict
/metrics
```

The API will load the selected model and return late delivery predictions.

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
