"""Paths, seeds and feature-set definitions shared by training and the backend."""
from pathlib import Path

SEED = 42
TEST_SIZE = 0.15
CV_FOLDS = 5

ML_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ML_ROOT / "data" / "raw" / "cardio" / "cardio_train.csv"
PROCESSED_CSV = ML_ROOT / "data" / "processed" / "cardio_clean.csv"
SPLIT_CSV = ML_ROOT / "data" / "splits" / "cardio_split.csv"
MODELS_DIR = ML_ROOT / "models"
RESULTS_DIR = ML_ROOT / "results"
FIGURES_DIR = ML_ROOT / "figures"

TARGET = "cardio"

# Inputs the app can collect. "bp" = blood pressure (home cuff / manual entry,
# smartwatches here can't measure it); "labs" = cholesterol + glucose (manual
# entry or lab-report OCR).
PROFILE_FEATURES = ["age_years", "sex_male", "height_cm", "weight_kg", "bmi",
                    "smoker", "alcohol", "active"]
BP_FEATURES = ["sbp", "dbp", "pulse_pressure", "map"]
LAB_FEATURES = ["cholesterol_cat", "glucose_cat"]

FEATURE_SETS = {
    "full": PROFILE_FEATURES + BP_FEATURES + LAB_FEATURES,
    "no_labs": PROFILE_FEATURES + BP_FEATURES,
    "no_bp": PROFILE_FEATURES + LAB_FEATURES,
    "profile_only": PROFILE_FEATURES,
}

FEATURE_LABELS = {
    "age_years": "Age", "sex_male": "Sex (male)", "height_cm": "Height",
    "weight_kg": "Weight", "bmi": "BMI", "smoker": "Smoking", "alcohol": "Alcohol",
    "active": "Physically active", "sbp": "Systolic BP", "dbp": "Diastolic BP",
    "pulse_pressure": "Pulse pressure", "map": "Mean arterial pressure",
    "cholesterol_cat": "Cholesterol", "glucose_cat": "Glucose",
}

# Clinical monotonic constraints for gradient-boosting models: +1 = predicted
# risk may only stay flat or rise as the feature increases, -1 = only stay flat
# or fall. Without them the models learn dataset artefacts (e.g. smoking or high
# glucose appearing protective), which would produce wrong explanations.
MONOTONE = {
    "age_years": 1, "sbp": 1, "dbp": 1, "pulse_pressure": 1, "map": 1,
    "cholesterol_cat": 1, "glucose_cat": 1, "smoker": 1, "alcohol": 1, "bmi": 1,
    "active": -1,
}

# Calibrated-probability bands -> risk category (validated on the test set by
# checking the observed CVD rate rises across bands).
CATEGORY_BANDS = [(0.30, "Low"), (0.50, "Borderline"), (0.70, "Intermediate"), (1.01, "High")]


def risk_category(p: float) -> str:
    for upper, name in CATEGORY_BANDS:
        if p < upper:
            return name
    return CATEGORY_BANDS[-1][1]
