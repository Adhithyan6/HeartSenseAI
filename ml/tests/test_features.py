import math

import pandas as pd

from heartsense_ml import config
from heartsense_ml.features import (cholesterol_to_category, from_raw_cardio,
                                    glucose_to_category, profile_row)


def test_lab_value_mapping():
    assert [cholesterol_to_category(v) for v in (180, 199.9, 200, 239, 240, 300)] == [1, 1, 2, 2, 3, 3]
    assert [glucose_to_category(v) for v in (85, 99, 100, 125, 126, 200)] == [1, 1, 2, 2, 3, 3]


def test_raw_conversion():
    raw = pd.DataFrame([{"id": 1, "age": 18263, "gender": 2, "height": 170, "weight": 72.25,
                         "ap_hi": 130, "ap_lo": 85, "cholesterol": 2, "gluc": 1,
                         "smoke": 0, "alco": 0, "active": 1, "cardio": 1}])
    df = from_raw_cardio(raw)
    row = df.iloc[0]
    assert math.isclose(row.age_years, 50.0, abs_tol=0.01)
    assert row.sex_male == 1
    assert math.isclose(row.bmi, 25.0, abs_tol=0.01)
    assert row.pulse_pressure == 45
    assert math.isclose(row["map"], 100.0)
    assert set(config.FEATURE_SETS["full"]).issubset(df.columns)


def test_profile_row_without_bp_or_labs():
    df = profile_row(age_years=45, sex_male=0, height_cm=160, weight_kg=64,
                     smoker=False, alcohol=False, active=True)
    assert df[config.FEATURE_SETS["profile_only"]].notna().all(axis=None)
    assert df[["sbp", "cholesterol_cat"]].isna().all(axis=None)


def test_feature_sets_are_nested():
    full = set(config.FEATURE_SETS["full"])
    for name, cols in config.FEATURE_SETS.items():
        assert set(cols) <= full, name
        assert len(cols) == len(set(cols)), name


def test_risk_category_bands():
    assert [config.risk_category(p) for p in (0.1, 0.35, 0.6, 0.9)] == \
        ["Low", "Borderline", "Intermediate", "High"]
