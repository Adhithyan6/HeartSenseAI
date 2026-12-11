"""Loads the trained risk models and turns a Profile into a prediction + reasons."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import shap

from heartsense_ml.config import risk_category
from heartsense_ml.features import (cholesterol_to_category, glucose_to_category,
                                    profile_row)
from heartsense_ml.prevent import PreventInputs, prevent_category, prevent_risk

from .schemas import Driver, PredictResponse, PreventResult, Profile

# Model features grouped into factors a user understands.
FACTOR_GROUPS = {
    "Blood pressure": ["sbp", "dbp", "pulse_pressure", "map"],
    "Age": ["age_years"],
    "Cholesterol": ["cholesterol_cat"],
    "Blood glucose": ["glucose_cat"],
    "Body weight (BMI)": ["bmi", "weight_kg", "height_cm"],
    "Smoking": ["smoker"],
    "Alcohol": ["alcohol"],
    "Physical activity": ["active"],
    "Sex": ["sex_male"],
}

CAT_NAMES = {1: "normal", 2: "above normal", 3: "well above normal"}


@dataclass
class LoadedModel:
    name: str
    feature_set: str
    features: list[str]
    model: object
    calibrator: object
    explainer: object


class RiskService:
    def __init__(self, models_dir: Path):
        self.models: dict[str, LoadedModel] = {}
        for path in sorted(Path(models_dir).glob("risk_model_*.joblib")):
            art = joblib.load(path)
            self.models[art["feature_set"]] = LoadedModel(
                name=art["model_name"], feature_set=art["feature_set"], features=art["features"],
                model=art["model"], calibrator=art["calibrator"],
                explainer=shap.TreeExplainer(art["model"]))
        if "profile_only" not in self.models:
            raise RuntimeError(f"No risk models found in {models_dir} - run ml training first")

    # -- helpers --------------------------------------------------------------
    @staticmethod
    def _glucose_category(p: Profile) -> int | None:
        if p.fasting_glucose is not None:
            return glucose_to_category(p.fasting_glucose)
        if p.hba1c is not None:  # ADA HbA1c cut-offs
            return 1 if p.hba1c < 5.7 else 2 if p.hba1c < 6.5 else 3
        if p.diabetes is not None:
            return 3 if p.diabetes else 1
        return None

    def _choose_feature_set(self, p: Profile) -> tuple[str, list[str]]:
        has_bp = p.sbp is not None
        has_labs = p.total_cholesterol is not None and self._glucose_category(p) is not None
        missing = []
        if not has_bp:
            missing.append("blood pressure")
        if not has_labs:
            missing.append("cholesterol and glucose (or HbA1c)")
        fs = {(True, True): "full", (True, False): "no_labs",
              (False, True): "no_bp", (False, False): "profile_only"}[(has_bp, has_labs)]
        return fs, missing

    def _frame(self, p: Profile):
        df = profile_row(age_years=p.age, sex_male=p.sex == "male", height_cm=p.height_cm,
                         weight_kg=p.weight_kg, smoker=p.smoker, alcohol=p.alcohol,
                         active=p.physically_active, sbp=p.sbp, dbp=p.dbp,
                         total_chol_mgdl=p.total_cholesterol)
        g = self._glucose_category(p)
        df["glucose_cat"] = np.nan if g is None else g
        return df

    @staticmethod
    def _detail(factor: str, p: Profile, row) -> str:
        if factor == "Blood pressure":
            return f"{p.sbp:.0f}/{p.dbp:.0f} mmHg"
        if factor == "Age":
            return f"{p.age:.0f} years"
        if factor == "Cholesterol":
            return f"{p.total_cholesterol:.0f} mg/dL ({CAT_NAMES[int(row['cholesterol_cat'])]})"
        if factor == "Blood glucose":
            return CAT_NAMES[int(row["glucose_cat"])]
        if factor == "Body weight (BMI)":
            return f"BMI {row['bmi']:.1f}"
        if factor == "Smoking":
            return "current smoker" if p.smoker else "non-smoker"
        if factor == "Alcohol":
            return "drinks alcohol" if p.alcohol else "no alcohol"
        if factor == "Physical activity":
            return "physically active" if p.physically_active else "not regularly active"
        if factor == "Sex":
            return p.sex
        return ""

    def _prevent(self, p: Profile) -> tuple[PreventResult | None, str | None]:
        missing = [n for n, v in (("systolic BP", p.sbp), ("total cholesterol", p.total_cholesterol),
                                  ("HDL cholesterol", p.hdl_cholesterol)) if v is None]
        if missing:
            return None, "PREVENT needs " + ", ".join(missing)
        if not 30 <= p.age <= 79:
            return None, "PREVENT is only valid for ages 30-79"
        assumed = []
        diabetes = p.diabetes
        if diabetes is None:
            g = self._glucose_category(p)
            diabetes = g == 3
            assumed.append("diabetes inferred from glucose/HbA1c" if g else "no diabetes assumed")
        egfr = p.egfr
        if egfr is None:
            egfr = 90.0
            assumed.append("normal kidney function (eGFR 90) assumed")
        if p.on_bp_medication is None:
            assumed.append("no blood-pressure medication assumed")
        if p.on_statin is None:
            assumed.append("no statin assumed")
        inp = PreventInputs(age=p.age, sex=p.sex, total_c=p.total_cholesterol, hdl_c=p.hdl_cholesterol,
                            sbp=p.sbp, diabetes=bool(diabetes), smoking=p.smoker, egfr=egfr,
                            bmi=p.weight_kg / (p.height_cm / 100) ** 2,
                            bp_treated=bool(p.on_bp_medication), statin=bool(p.on_statin))
        r10 = prevent_risk(inp, "10yr")
        r30 = prevent_risk(inp, "30yr") if p.age <= 59 else None  # 30-yr equations: ages 30-59
        return PreventResult(ten_year_total_cvd=round(r10, 4),
                             thirty_year_total_cvd=None if r30 is None else round(r30, 4),
                             category=prevent_category(r10), assumed=assumed), None

    # -- public -----------------------------------------------------------------
    def predict(self, p: Profile) -> PredictResponse:
        fs, missing = self._choose_feature_set(p)
        m = self.models[fs]
        X = self._frame(p)[m.features]
        raw = float(m.model.predict_proba(X)[:, 1][0])
        prob = float(m.calibrator.predict([raw])[0])

        sv = m.explainer.shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        sv = sv[0] if sv.ndim == 2 else sv[0, :, 1]
        contrib = dict(zip(m.features, sv))
        row = X.iloc[0]
        drivers = []
        for factor, cols in FACTOR_GROUPS.items():
            used = [c for c in cols if c in contrib]
            if not used:
                continue
            impact = float(sum(contrib[c] for c in used))
            if abs(impact) < 0.02:
                continue
            drivers.append(Driver(factor=factor, direction="raises" if impact > 0 else "lowers",
                                  impact=round(impact, 3), detail=self._detail(factor, p, row)))
        raising = sorted([d for d in drivers if d.impact > 0], key=lambda d: -d.impact)[:3]
        lowering = sorted([d for d in drivers if d.impact < 0], key=lambda d: d.impact)[:3]
        prevent, reason = self._prevent(p)
        return PredictResponse(risk_probability=round(prob, 4), category=risk_category(prob),
                               feature_set=fs, model=m.name, top_drivers=raising,
                               protective_factors=lowering, missing_inputs=missing,
                               prevent=prevent, prevent_unavailable_reason=reason)
