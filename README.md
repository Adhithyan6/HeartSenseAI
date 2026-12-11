# HeartSense AI

Cardiovascular risk assessment that combines a person's profile, optional lab
values and smartwatch data (through Android Health Connect) to estimate and
explain their cardiac risk category.

> **Not a diagnostic device.** HeartSense AI is a research prototype for risk
> awareness. It does not diagnose, treat or rule out any disease. Always consult
> a qualified clinician.

Developed at SRM Institute of Science and Technology, Dept. of Computational
Intelligence. Authors: Mohammed Shajith, Adhithyan R. Guide: Dr. R. Mohandas.

## Architecture

```
Smartwatch -> Health Connect --+
Profile (age, sex, weight...) --+--> Android app (Kotlin + Compose) --> FastAPI backend
Lab report photo (OCR) ---------+                                      |- Risk model (tuned GBM, SHAP)
ECG photo ----------------------+                                      |- AHA PREVENT baseline
                                                                       |- ECG image CNN
                                                                       |- Wearable trend analyser
                                                                       +- Fusion -> category + reasons
```

* The app reads wearable data **only from Health Connect**, so it works with any
  watch that syncs there (tested with a Fire-Boltt Ninja 2 Max via Da Fit).
* The wearable module builds a personal baseline and flags sustained
  deviations; those flags adjust and explain the risk, they are not model features.

## Repository layout

| Folder | Contents | Status |
|---|---|---|
| [`ml/`](ml/) | Risk-model training, PREVENT baseline, evaluation, paper figures | in progress |
| `backend/` | FastAPI service: `/predict`, `/explain`, model loading | next |
| `android/` | Kotlin + Jetpack Compose app | planned |
| `docs/` | Design notes | - |

## Quick start (ML)

```bash
cd ml
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
./scripts/download_data.sh
.venv/bin/python -m pytest -q
.venv/bin/python -m heartsense_ml.train
```

On macOS, XGBoost and LightGBM need `brew install libomp`.
