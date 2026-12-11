"""AHA PREVENT base equations (10- and 30-year risk).

Reference: Khan SS et al. "Development and Validation of the American Heart
Association's PREVENT Equations." Circulation 2024;149:430-449.

Valid for adults aged 30-79 without known cardiovascular disease. Inputs are
clipped to the ranges the equations were developed on (same ranges as the
reference `preventr` R package).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

OUTCOMES = ("total_cvd", "ascvd", "heart_failure", "chd", "stroke")
MGDL_TO_MMOL = 0.02586  # cholesterol mg/dL -> mmol/L

# Allowed input ranges (values outside are clipped, ages outside are rejected).
RANGES = {
    "total_c": (130.0, 320.0),  # mg/dL
    "hdl_c": (20.0, 100.0),     # mg/dL
    "sbp": (90.0, 180.0),       # mmHg
    "bmi": (18.5, 39.9),        # kg/m2
    "egfr": (15.0, 140.0),      # mL/min/1.73m2
}
AGE_RANGE = (30, 79)


@lru_cache(maxsize=1)
def _coefficients() -> dict:
    path = Path(__file__).with_name("prevent_coefficients.json")
    return json.loads(path.read_text())["models"]


@dataclass
class PreventInputs:
    age: float
    sex: str            # "female" / "male"
    total_c: float      # mg/dL
    hdl_c: float        # mg/dL
    sbp: float          # mmHg
    diabetes: bool
    smoking: bool
    egfr: float = 90.0
    bmi: float = 25.0
    bp_treated: bool = False
    statin: bool = False


def _terms(age, total_c, hdl_c, sbp, dm, smoking, egfr, bmi, bp_tx, statin) -> dict:
    """Centered/transformed predictor terms; works on scalars or numpy arrays."""
    clip = lambda x, k: np.clip(np.asarray(x, dtype=float), *RANGES[k])
    total_c, hdl_c, sbp = clip(total_c, "total_c"), clip(hdl_c, "hdl_c"), clip(sbp, "sbp")
    egfr, bmi = clip(egfr, "egfr"), clip(bmi, "bmi")
    dm, smoking = np.asarray(dm, float), np.asarray(smoking, float)
    bp_tx, statin = np.asarray(bp_tx, float), np.asarray(statin, float)

    a = (np.asarray(age, float) - 55.0) / 10.0
    non_hdl = (total_c - hdl_c) * MGDL_TO_MMOL - 3.5
    hdl = (hdl_c * MGDL_TO_MMOL - 1.3) / 0.3
    sbp_lt = (np.minimum(sbp, 110) - 110) / 20
    sbp_ge = (np.maximum(sbp, 110) - 130) / 20
    bmi_lt = (np.minimum(bmi, 30) - 25) / 5
    bmi_ge = (np.maximum(bmi, 30) - 30) / 5
    egfr_lt = (np.minimum(egfr, 60) - 60) / -15
    egfr_ge = (np.maximum(egfr, 60) - 90) / -15
    return {
        "age": a, "age_squared": a ** 2, "non_hdl_c": non_hdl, "hdl_c": hdl,
        "sbp_lt_110": sbp_lt, "sbp_gte_110": sbp_ge, "dm": dm, "smoking": smoking,
        "bmi_lt_30": bmi_lt, "bmi_gte_30": bmi_ge,
        "egfr_lt_60": egfr_lt, "egfr_gte_60": egfr_ge,
        "bp_tx": bp_tx, "statin": statin,
        "bp_tx_sbp_gte_110": bp_tx * sbp_ge, "statin_non_hdl_c": statin * non_hdl,
        "age_non_hdl_c": a * non_hdl, "age_hdl_c": a * hdl, "age_sbp_gte_110": a * sbp_ge,
        "age_dm": a * dm, "age_smoking": a * smoking, "age_bmi_gte_30": a * bmi_ge,
        "age_egfr_lt_60": a * egfr_lt,
    }


def prevent_risk_arrays(age, female, total_c, hdl_c, sbp, diabetes, smoking,
                        egfr=90.0, bmi=25.0, bp_treated=0, statin=0,
                        horizon: str = "10yr", outcome: str = "total_cvd") -> np.ndarray:
    """Vectorised PREVENT risk. `female` is a boolean array/scalar."""
    if horizon not in ("10yr", "30yr"):
        raise ValueError("horizon must be '10yr' or '30yr'")
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {OUTCOMES}")
    t = _terms(age, total_c, hdl_c, sbp, diabetes, smoking, egfr, bmi, bp_treated, statin)
    female = np.asarray(female, bool)
    logit = np.zeros(np.broadcast(*t.values(), female).shape)
    for sex_key, mask in (("female", female), ("male", ~female)):
        coefs = _coefficients()[horizon][f"{sex_key}_{outcome}"]
        lo = coefs["constant"] + sum(coefs[k] * t[k] for k in coefs if k != "constant")
        logit = np.where(mask, lo, logit)
    return 1.0 / (1.0 + np.exp(-logit))


def prevent_risk(inp: PreventInputs, horizon: str = "10yr", outcome: str = "total_cvd") -> float:
    """Single-person PREVENT risk (probability 0-1)."""
    if not AGE_RANGE[0] <= inp.age <= AGE_RANGE[1]:
        raise ValueError(f"PREVENT is only valid for ages {AGE_RANGE[0]}-{AGE_RANGE[1]}")
    sex = inp.sex.lower()
    if sex not in ("female", "male", "f", "m"):
        raise ValueError("sex must be 'female' or 'male'")
    return float(prevent_risk_arrays(
        inp.age, sex.startswith("f"), inp.total_c, inp.hdl_c, inp.sbp, inp.diabetes,
        inp.smoking, inp.egfr, inp.bmi, inp.bp_treated, inp.statin, horizon, outcome))


def prevent_category(risk_10yr: float) -> str:
    """AHA 10-year total-CVD categories used with PREVENT."""
    if risk_10yr < 0.05:
        return "Low"
    if risk_10yr < 0.075:
        return "Borderline"
    if risk_10yr < 0.20:
        return "Intermediate"
    return "High"
