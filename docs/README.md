# Insurance Premium Prediction

Predicts insurance premium categories using a pre-trained classification model and exposes a small FastAPI service.

---

**Contents (single-file documentation)**

- Overview
- Quickstart (install & run)
- API (endpoints, request/response examples)
- Model & inputs (what is required and computed fields)
- Development & updating the model
- Contributing & changelog notes

---

## Overview

This project serves a pre-trained classification model via FastAPI to predict insurance premium categories. The service validates inputs using Pydantic, computes derived features (BMI, age group, lifestyle risk, city tier), and returns predicted label with class probabilities.

Key files:
- `app.py` — FastAPI app and endpoints
- `model/predict.py` — model loader and `predict_output` wrapper
- `model/model.pkl` — pickled sklearn-like classifier (must implement `predict` and `predict_proba`)
- `schema/` — Pydantic models for request and response

## Quickstart

Requirements: Python 3.11+ recommended

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Unix / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

Run locally with Uvicorn:

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

OpenAPI docs: `http://127.0.0.1:8000/docs`

Docker (optional):

```bash
docker build -t insurance-premium-prediction .
docker run -p 8000:8000 insurance-premium-prediction
```

---

## API

Endpoints summary:

- `GET /` — service welcome message
- `GET /health` — health, `MODEL_VERSION`, and whether model loaded
- `POST /predict` — prediction endpoint

### POST /predict

Request body: JSON matching the Pydantic `UserInput`. Required fields:

- `age` (int) — age in years
- `weight` (float) — weight in kg
- `height` (float) — height in meters
- `income_lpa` (float) — annual income in LPA
- `smoker` (bool)
- `city` (str)
- `occupation` (one of: `retired`, `freelancer`, `student`, `government_job`, `business_owner`, `unemployed`, `private_job`)

Computed fields (derived by `UserInput`):

- `bmi` — computed from `weight` and `height`
- `lifestyle_risk` — `low`/`medium`/`high` based on `smoker` and `bmi`
- `age_group` — `young`/`adult`/`middle_aged`/`senior`
- `city_tier` — integer 1/2/3, resolved via `config/city_tier.py`

Server converts the validated model into the flattened dict the model expects:

```json
{
  "bmi": 28.4,
  "age_group": "adult",
  "lifestyle_risk": "medium",
  "city_tier": 1,
  "income_lpa": 12.5,
  "occupation": "private_job"
}
```

Example request (curl):

```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" \
  -d '{"age":33,"weight":82.0,"height":1.7,"income_lpa":12.5,"smoker":false,"city":"Mumbai","occupation":"private_job"}'
```

Example response (schema `PredictionResponse`):

```json
{
  "predicted_category": "High",
  "confidence": 0.84,
  "class_probabilities": {"Low":0.01, "Medium":0.15, "High":0.84}
}
```

Server errors return HTTP 500 with the error message when model prediction fails.

---

## Model internals

- The model is loaded in `model/predict.py` from `model/model.pkl` using `pickle`.
- The model is expected to be a classifier with `classes_`, `predict`, and `predict_proba`.
- `MODEL_VERSION` is defined in `model/predict.py`; bump it when releasing a new model.

Prediction flow:

1. Receive validated `UserInput` (Pydantic handles validation and derived fields).
2. Construct a single-row `pandas.DataFrame` with the features the model expects.
3. Call `model.predict` to get the class and `model.predict_proba` for probability distribution.
4. Return a JSON with predicted label, confidence (max probability), and per-class probabilities.

### Updating the model

When you replace `model/model.pkl`:

1. Ensure the model accepts the same feature names and ordering used by the service.
2. Replace the pickle file in `model/model.pkl`.
3. Update `MODEL_VERSION` in `model/predict.py`.
4. Add a short note to `CHANGELOG.md` (or update README changelog section).

Notes: prefer rebuilding the model in a reproducible environment and include preprocessing steps in training so production consumption is deterministic.

---

## Validation and edge cases

- `UserInput` enforces ranges (e.g., `age` 0-120, `height` < 2.5 m). Invalid requests return HTTP 422 with Pydantic validation details.
- Cities are normalized by `UserInput` before lookup in `config/city_tier.py`.

---

## Development & testing

Local development:

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
uvicorn app:app --reload
```

Add tests with `pytest` and run `pytest` from repo root.

---

## Contributing & changelog (short)

If you plan to contribute:

- Open a PR with focused changes and tests.
- Add an entry to the changelog section (below) for user-visible changes.

Changelog (short):

- 1.0.0 — initial: API, model serving, and documentation consolidated into this README.

---

## Troubleshooting

- If `model/model.pkl` fails to load, verify the file exists and was pickled with a compatible sklearn/python version.
- If predictions are incorrect, check that the model expects the same preprocessed features as produced by `UserInput` computed fields.

---

If you'd like, I can also:

- Add example unit tests for the `predict_output` wrapper and `UserInput` validation.
- Commit these changes on a new git branch.

