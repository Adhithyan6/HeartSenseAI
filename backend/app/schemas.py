"""Request/response models for the HeartSense API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

DISCLAIMER = ("HeartSense AI estimates cardiovascular risk for awareness only. It is not a "
              "diagnostic device and does not replace a medical examination. Consult a "
              "qualified clinician about your heart health.")


class Profile(BaseModel):
    """Everything the app may know about the user. Only the first block is required."""
    age: float = Field(..., ge=18, le=100, description="Years")
    sex: Literal["female", "male"]
    height_cm: float = Field(..., ge=120, le=220)
    weight_kg: float = Field(..., ge=30, le=200)
    smoker: bool = False
    alcohol: bool = False
    physically_active: bool = True

    # Blood pressure (manual entry / home cuff)
    sbp: float | None = Field(None, ge=80, le=250, description="Systolic BP, mmHg")
    dbp: float | None = Field(None, ge=40, le=160, description="Diastolic BP, mmHg")

    # Labs (manual entry or lab-report OCR), mg/dL unless stated
    total_cholesterol: float | None = Field(None, ge=80, le=500)
    hdl_cholesterol: float | None = Field(None, ge=10, le=150)
    fasting_glucose: float | None = Field(None, ge=40, le=600)
    hba1c: float | None = Field(None, ge=3, le=20, description="%")
    egfr: float | None = Field(None, ge=5, le=200, description="mL/min/1.73m2")

    # History / medication
    diabetes: bool | None = None
    on_bp_medication: bool | None = None
    on_statin: bool | None = None

    @model_validator(mode="after")
    def _bp_pair(self):
        if (self.sbp is None) != (self.dbp is None):
            raise ValueError("Provide both sbp and dbp, or neither")
        if self.sbp is not None and self.sbp <= self.dbp:
            raise ValueError("sbp must be greater than dbp")
        return self


class Driver(BaseModel):
    factor: str
    direction: Literal["raises", "lowers"]
    impact: float = Field(..., description="SHAP contribution, log-odds")
    detail: str


class PreventResult(BaseModel):
    ten_year_total_cvd: float
    thirty_year_total_cvd: float | None
    category: str
    assumed: list[str]


class PredictResponse(BaseModel):
    risk_probability: float
    category: Literal["Low", "Borderline", "Intermediate", "High"]
    feature_set: str
    model: str
    top_drivers: list[Driver]
    protective_factors: list[Driver]
    missing_inputs: list[str]
    prevent: PreventResult | None
    prevent_unavailable_reason: str | None = None
    disclaimer: str = DISCLAIMER


class WhatIfRequest(BaseModel):
    profile: Profile
    changes: dict[str, float | bool] = Field(
        ..., description="Fields of Profile to override, e.g. {'sbp': 120, 'dbp': 80, 'smoker': false}")


class WhatIfResponse(BaseModel):
    baseline: PredictResponse
    scenario: PredictResponse
    risk_change: float
