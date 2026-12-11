# HeartSense AI: risk model

Trains and evaluates the cardiovascular-risk model, the AHA PREVENT clinical
baseline, and produces all metrics and figures used in the paper.

## Dataset

[Kaggle Cardiovascular Disease dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset):
70,000 patients, 11 features (age, sex, height, weight, systolic/diastolic BP,
cholesterol category, glucose category, smoking, alcohol, physical activity),
binary label "cardiovascular disease present". Chosen over Cleveland (~300
patients) because every feature is something the app can actually collect.

`./scripts/download_data.sh` fetches it into `data/raw/cardio/` (not committed).

**Cleaning** removes implausible records (heights outside 120-220 cm, BP outside
physiological ranges, systolic <= diastolic, etc.). Every rule and its row count
is written to `results/cleaning_log.json`: 70,000 -> 68,557 records.

**Split**: stratified 85 % development / 15 % held-out test, seed 42. Record IDs
are saved in `data/splits/cardio_split.csv` (committed) so every run, and the
paper, uses the same test set.

## Protocol (`python -m heartsense_ml.train`)

1. **Models**: Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost,
   MLP, plus an average of the top 3.
2. **Tuning**: Optuna (TPE sampler, seeded, median pruning); objective = mean
   5-fold stratified CV ROC-AUC on the development set.
3. **Clinical monotonic constraints** on the gradient-boosting models: predicted
   risk can only stay flat or rise with age, BP, cholesterol, glucose, smoking,
   alcohol and BMI, and only stay flat or fall with physical activity
   (`config.MONOTONE`). Without them the
   models learn dataset artefacts (smoking and high glucose looked protective),
   which would produce wrong explanations in the app. The AUC cost is reported
   as the "no constraints" row of the comparison table.
4. **Selection**: best mean CV AUC among single models -> refit on all dev data.
5. **Calibration**: isotonic regression fitted on out-of-fold dev predictions.
6. **Test evaluation, done once**: AUC with 1,000-sample bootstrap 95 % CI, PR-AUC,
   accuracy, precision, recall, specificity, F1, Brier score, log-loss, ECE.
7. **Feature-set ablation**: full / no labs / no BP / profile only. One
   calibrated model per set is saved so the app can still predict when BP or
   lab values are missing.
8. **AHA PREVENT baseline** (`prevent.py`, verified against all 10 published
   reference values in `tests/test_prevent.py`) on the test set, ages 30-79.
   Assumptions needed because the dataset lacks HDL, eGFR, numeric cholesterol
   and medication data are listed in `results/prevent_comparison.json`. PREVENT
   predicts 10-year incident CVD while this label is prevalent CVD, so only
   discrimination (AUC) is compared, with a paired bootstrap test.
9. **Explainability**: SHAP (TreeExplainer) global importance + summary plot.

## Outputs

| Path | What |
|---|---|
| `results/metrics.json` | Full run summary (shipped model, metrics, PREVENT, versions) |
| `results/model_comparison.csv` | All models: CV AUC +- SD and test metrics with CIs |
| `results/feature_set_ablation.csv` | Input-configuration ablation |
| `results/prevent_comparison.json` | Model vs PREVENT |
| `results/risk_categories_test.csv` | Low/Borderline/Intermediate/High bands with observed CVD rates |
| `results/shap_importance.csv` | Mean absolute SHAP per feature |
| `results/best_params.json`, `optuna_history.json` | Tuned hyper-parameters and every trial |
| `figures/*.png / *.pdf` | Paper figures (IEEE column width, 300 dpi + vector) |
| `models/risk_model_<feature_set>.joblib` | Model + calibrator + metadata, loaded by the backend |

## Lab values -> model inputs

The dataset stores cholesterol and glucose as categories (normal / above /
well above). Numeric lab values from the app or OCR are mapped with standard
cut-offs (`features.py`): total cholesterol <200 / 200-239 / >=240 mg/dL (NCEP
ATP III), fasting glucose <100 / 100-125 / >=126 mg/dL (ADA).
