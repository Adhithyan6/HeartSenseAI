"""HeartSense AI API.

Run locally:  .venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
Docs:         http://localhost:8000/docs
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import ValidationError

from .risk import RiskService
from .schemas import DISCLAIMER, PredictResponse, Profile, WhatIfRequest, WhatIfResponse

MODELS_DIR = Path(os.getenv("HEARTSENSE_MODELS_DIR",
                            Path(__file__).resolve().parents[2] / "ml" / "models"))
API_KEY = os.getenv("HEARTSENSE_API_KEY")  # unset = no auth (local development only)

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["risk"] = RiskService(MODELS_DIR)
    yield
    state.clear()


app = FastAPI(title="HeartSense AI", version="0.1.0", lifespan=lifespan,
              description="Cardiovascular risk estimation. " + DISCLAIMER)


def require_key(x_api_key: str | None = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


@app.get("/health")
def health():
    svc: RiskService = state["risk"]
    return {"status": "ok", "models": {k: m.name for k, m in svc.models.items()}}


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(require_key)])
def predict(profile: Profile):
    return state["risk"].predict(profile)


@app.post("/what-if", response_model=WhatIfResponse, dependencies=[Depends(require_key)])
def what_if(req: WhatIfRequest):
    unknown = set(req.changes) - set(Profile.model_fields)
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown fields: {sorted(unknown)}")
    try:
        scenario_profile = Profile(**{**req.profile.model_dump(), **req.changes})
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors(include_url=False))
    svc: RiskService = state["risk"]
    base, scen = svc.predict(req.profile), svc.predict(scenario_profile)
    return WhatIfResponse(baseline=base, scenario=scen,
                          risk_change=round(scen.risk_probability - base.risk_probability, 4))
