# MLflow Implementation Notes

## Logged model families

The scripted workflow now records two distinct model families in the same experiment:

1. Random Forest baseline reproduced from notebook 02, Experiment 7.
2. XGBoost with oversampling as the deployment candidate.

Both candidates use the same feature table, preprocessing contract, random seed, split, threshold, and evaluation functions. This makes the comparison defensible and reproducible.

## Random Forest run

Run with:

```powershell
python scripts/train_random_forest.py
```

The Run logs a complete sklearn inference pipeline under `model`. It is intentionally not promoted to the Model Registry because XGBoost remains the selected serving model.

## Candidate comparison

Run with:

```powershell
python scripts/train_candidate_models.py
```

The script creates two MLflow runs and local JSON/CSV comparison artifacts. PR-AUC is the primary ranking metric because the positive late-delivery class is imbalanced.

## Final model registration

Run XGBoost and then register it:

```powershell
python scripts/train_model.py
python scripts/register_model.py
```

The registry workflow creates a classifier version and a preprocessor version from the same Run, stores the exact preprocessor version as a classifier tag, assigns the configured alias, and reloads both components for a prediction smoke test.

## API response contract

`POST /predict` and `POST /predict-batch` return:

- `order_id`
- prediction and label
- late-delivery probability
- risk level
- decision threshold
- model name and version
- short explanation
- recommended operational action

The identifier is excluded from the feature DataFrame before preprocessing.
