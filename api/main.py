"""FastAPI scoring service.

POST /score   hourly records for one ICU stay (PhysioNet 2019 schema) -> hourly risk,
              alert flags (frozen threshold), first-alert hour, and the top feature
              contributions at the latest hour (LightGBM TreeSHAP via pred_contrib).
GET  /health  liveness
GET  /model   model card metadata

Run:  uvicorn api.main:app --port 8000
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

import lightgbm as lgb
import numpy as np
import polars as pl
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sepsis_ews.config import ALL_RAW, PID, SITE, T  # noqa: E402
from sepsis_ews.features import build_features  # noqa: E402

DEPLOY = Path(os.environ.get("SEPSIS_DEPLOY_JSON", ROOT / "models" / "deploy.json"))
META = json.loads(DEPLOY.read_text())
BOOSTER = lgb.Booster(model_file=str(ROOT / META["model_file"]))
FEATS = BOOSTER.feature_name()
THRESHOLD = float(META["threshold"])

app = FastAPI(title="Sepsis early-warning scoring service", version=META.get("version", "1.0.0"),
              description="Research prototype. Not a medical device; not for clinical use.")


class HourRecord(BaseModel):
    model_config = {"extra": "forbid"}
    HR: Optional[float] = None; O2Sat: Optional[float] = None; Temp: Optional[float] = None
    SBP: Optional[float] = None; MAP: Optional[float] = None; DBP: Optional[float] = None
    Resp: Optional[float] = None; EtCO2: Optional[float] = None; BaseExcess: Optional[float] = None
    HCO3: Optional[float] = None; FiO2: Optional[float] = None; pH: Optional[float] = None
    PaCO2: Optional[float] = None; SaO2: Optional[float] = None; AST: Optional[float] = None
    BUN: Optional[float] = None; Alkalinephos: Optional[float] = None; Calcium: Optional[float] = None
    Chloride: Optional[float] = None; Creatinine: Optional[float] = None; Bilirubin_direct: Optional[float] = None
    Glucose: Optional[float] = None; Lactate: Optional[float] = None; Magnesium: Optional[float] = None
    Phosphate: Optional[float] = None; Potassium: Optional[float] = None; Bilirubin_total: Optional[float] = None
    TroponinI: Optional[float] = None; Hct: Optional[float] = None; Hgb: Optional[float] = None
    PTT: Optional[float] = None; WBC: Optional[float] = None; Fibrinogen: Optional[float] = None
    Platelets: Optional[float] = None
    Age: Optional[float] = None; Gender: Optional[float] = None; Unit1: Optional[float] = None
    Unit2: Optional[float] = None; HospAdmTime: Optional[float] = None; ICULOS: Optional[float] = None


class ScoreRequest(BaseModel):
    patient_id: str = Field(default="anonymous", max_length=64)
    records: list[HourRecord] = Field(min_length=1, max_length=2000, description="one record per ICU hour, oldest first")
    top_k: int = Field(default=5, ge=0, le=25)


class Contribution(BaseModel):
    feature: str
    value: Optional[float]
    contribution: float


class ScoreResponse(BaseModel):
    patient_id: str
    model_version: str
    threshold: float
    risk: list[float]
    alert: list[bool]
    first_alert_hour: Optional[int]
    latest_risk: float
    latest_alert: bool
    top_contributions_latest: list[Contribution]


def featurise(req: ScoreRequest) -> pl.DataFrame:
    rows = [r.model_dump() for r in req.records]
    df = pl.DataFrame(rows, schema={c: pl.Float32 for c in ALL_RAW})
    df = df.with_columns(pl.lit(req.patient_id).alias(PID), pl.lit("deploy").alias(SITE),
                         pl.int_range(pl.len()).cast(pl.Int32).alias(T))
    if df["ICULOS"].null_count() == df.height:
        df = df.with_columns((pl.col(T) + 1).cast(pl.Float32).alias("ICULOS"))
    return build_features(df)


@app.get("/health")
def health():
    return {"status": "ok", "model": META["model_file"], "n_features": len(FEATS)}


@app.get("/model")
def model_meta():
    return META


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    try:
        fe = featurise(req)
    except Exception as e:  # malformed numeric input etc.
        raise HTTPException(status_code=422, detail=f"could not build features: {e}") from e
    X = fe.select(FEATS).to_numpy().astype(np.float32)
    X[~np.isfinite(X)] = np.nan
    risk = BOOSTER.predict(X)
    alert = risk >= THRESHOLD
    contrib = BOOSTER.predict(X[-1:], pred_contrib=True)[0][:-1]
    top = np.argsort(-np.abs(contrib))[: req.top_k]
    first = int(np.argmax(alert)) if alert.any() else None
    return ScoreResponse(
        patient_id=req.patient_id, model_version=META.get("version", "1.0.0"), threshold=THRESHOLD,
        risk=[round(float(r), 5) for r in risk], alert=[bool(a) for a in alert], first_alert_hour=first,
        latest_risk=float(risk[-1]), latest_alert=bool(alert[-1]),
        top_contributions_latest=[Contribution(feature=FEATS[j], value=None if np.isnan(X[-1, j]) else float(X[-1, j]),
                                               contribution=float(contrib[j])) for j in top],
    )
