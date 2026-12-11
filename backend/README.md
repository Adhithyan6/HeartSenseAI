# HeartSense AI: backend (FastAPI)

Serves the trained risk models from `../ml/models/` and the AHA PREVENT baseline.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000   # docs at /docs
```

Set `HEARTSENSE_API_KEY` to require an `X-API-Key` header (leave unset for local dev).
`HEARTSENSE_MODELS_DIR` overrides the model folder.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Loaded models |
| POST | `/predict` | Risk probability, category, top 3 drivers, protective factors, PREVENT 10/30-yr |
| POST | `/what-if` | Same profile with changes (e.g. lower BP, quit smoking) and the resulting risk change |

The model is picked from what the user has provided: `full` (BP + labs), `no_labs`,
`no_bp` or `profile_only`; `missing_inputs` tells the app what would improve the
estimate. Glucose category comes from fasting glucose, else HbA1c (ADA cut-offs),
else the diabetes flag. Drivers are SHAP values grouped into user-level factors
(e.g. systolic, diastolic, pulse pressure and MAP -> "Blood pressure").

Coming next: ECG-image classifier, lab-report OCR support, wearable trend analysis, fusion.
