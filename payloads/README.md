# API Payload Examples

Sample request bodies for the FastAPI prediction endpoints.

The records were taken from `data/raw/raw_data.csv` lines 7–18. They include only the 21 model feature fields. The target column `is_late` was removed because it is not accepted by the API.

## Files

| File | Endpoint | Description |
|---|---|---|
| `predict.json` | `POST /predict` | Single order feature object |
| `predict-batch.json` | `POST /predict-batch` | Batch request with a `records` array |
| `records.json` | — | Raw JSON array of the 12 sample records |

## Run the API first

From the project root:

```bash
pip install -r requirements-api.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## `POST /predict`

Request body: one `OrderFeatures` object.

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d @payloads/predict.json
```

Example response:

```json
{
  "prediction": 1,
  "prediction_label": "late",
  "probability": 0.73,
  "threshold": 0.5
}
```

## `POST /predict-batch`

Request body:

```json
{
  "records": [ ... ]
}
```

The file `predict-batch.json` already uses this shape.

```bash
curl -X POST "http://127.0.0.1:8000/predict-batch" \
  -H "Content-Type: application/json" \
  -d @payloads/predict-batch.json
```

Example response:

```json
{
  "count": 12,
  "predictions": [
    {
      "prediction": 1,
      "prediction_label": "late",
      "probability": 0.73,
      "threshold": 0.5
    }
  ]
}
```

## Notes

- Allowed fields are defined in `app/schemas.py` as `OrderFeatures`.
- Do not send `is_late`, `order_id`, or other forbidden columns.
- `max_payment_installments` must be an integer in the API payload.
- Batch size is limited to 100 records per request.

## Source rows

The 12 records correspond to these CSV rows:

```text
data/raw/raw_data.csv:7-18
```

Ground-truth `is_late` values in the source file for manual checking:

| Row | `is_late` |
|---:|---:|
| 7 | 1 |
| 8 | 0 |
| 9 | 0 |
| 10 | 1 |
| 11 | 1 |
| 12 | 0 |
| 13 | 0 |
| 14 | 0 |
| 15 | 0 |
| 16 | 0 |
| 17 | 0 |
| 18 | 0 |
