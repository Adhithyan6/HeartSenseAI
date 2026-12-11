"""Feature engineering shared by training and the backend (single source of truth).

The Kaggle cardio dataset records cholesterol and glucose as categories
(1 = normal, 2 = above normal, 3 = well above normal) with no published cut-offs.
The app collects numeric lab values, so we map them with standard clinical
thresholds:
  * total cholesterol (NCEP ATP III): <200 / 200-239 / >=240 mg/dL
  * fasting glucose (ADA): <100 / 100-125 / >=126 mg/dL
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def cholesterol_to_category(total_chol_mgdl: float) -> int:
    if total_chol_mgdl < 200:
        return 1
    if total_chol_mgdl < 240:
        return 2
    return 3


def glucose_to_category(fasting_glucose_mgdl: float) -> int:
    if fasting_glucose_mgdl < 100:
        return 1
    if fasting_glucose_mgdl < 126:
        return 2
    return 3


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add BMI, pulse pressure and mean arterial pressure (works on any frame
    with height_cm/weight_kg and optionally sbp/dbp)."""
    out = df.copy()
    out["bmi"] = out["weight_kg"] / (out["height_cm"] / 100.0) ** 2
    if {"sbp", "dbp"}.issubset(out.columns):
        out["pulse_pressure"] = out["sbp"] - out["dbp"]
        out["map"] = out["dbp"] + (out["sbp"] - out["dbp"]) / 3.0
    return out


def from_raw_cardio(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename/convert the Kaggle cardio columns to the app's feature names."""
    df = pd.DataFrame({
        "id": raw["id"],
        "age_years": raw["age"] / 365.25,
        "sex_male": (raw["gender"] == 2).astype(int),
        "height_cm": raw["height"].astype(float),
        "weight_kg": raw["weight"].astype(float),
        "sbp": raw["ap_hi"].astype(float),
        "dbp": raw["ap_lo"].astype(float),
        "cholesterol_cat": raw["cholesterol"].astype(int),
        "glucose_cat": raw["gluc"].astype(int),
        "smoker": raw["smoke"].astype(int),
        "alcohol": raw["alco"].astype(int),
        "active": raw["active"].astype(int),
        "cardio": raw["cardio"].astype(int),
    })
    return add_derived(df)


def profile_row(age_years, sex_male, height_cm, weight_kg, smoker, alcohol, active,
                sbp=None, dbp=None, total_chol_mgdl=None, fasting_glucose_mgdl=None) -> pd.DataFrame:
    """Build a one-row feature frame from what the app collects. Missing BP/labs
    stay NaN; the caller picks the feature set that matches what is present."""
    row = {
        "age_years": age_years, "sex_male": int(sex_male), "height_cm": height_cm,
        "weight_kg": weight_kg, "smoker": int(smoker), "alcohol": int(alcohol),
        "active": int(active),
        "sbp": np.nan if sbp is None else float(sbp),
        "dbp": np.nan if dbp is None else float(dbp),
        "cholesterol_cat": np.nan if total_chol_mgdl is None else cholesterol_to_category(total_chol_mgdl),
        "glucose_cat": np.nan if fasting_glucose_mgdl is None else glucose_to_category(fasting_glucose_mgdl),
    }
    return add_derived(pd.DataFrame([row]))
