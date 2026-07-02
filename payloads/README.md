# API Payload Examples

Sample request bodies for the FastAPI prediction endpoints.

Every record includes an `order_id` for traceability plus the 21 model feature fields. The API returns the same identifier with the probability, risk level, model metadata, explanation, and recommended action. The identifier is never passed to the model.

## Files

| File | Endpoint | Description |
|---|---|---|
| `predict.json` | `POST /predict` | Single order request |
| `predict-batch.json` | `POST /predict-batch` | Batch request with a `records` array |
| `records.json` | — | Raw JSON array of sample requests |

## Single prediction

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d @payloads/predict.json
```

Example response:

```json
{
  "order_id": "sample-order-001",
  "prediction": 0,
  "prediction_label": "on_time",
  "late_delivery_probability": 0.29,
  "probability": 0.29,
  "risk_level": "medium",
  "threshold": 0.5,
  "model_name": "xgboost_oversample_only_v0",
  "model_version": "3",
  "explanation": "The estimated late-delivery probability is 0.290, which is below the decision threshold of 0.500; the order is classified as medium risk.",
  "recommended_action": "Review seller and shipment status and consider proactive customer communication."
}
```

## Batch prediction

```bash
curl -X POST "http://127.0.0.1:8000/predict-batch" \
  -H "Content-Type: application/json" \
  -d @payloads/predict-batch.json
```

Batch size is limited to 100 records.
