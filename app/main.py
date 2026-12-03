"""Prediction API: educational demo using a synthetic data model."""
from contextlib import asynccontextmanager
from pathlib import Path
import json
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(ARTIFACTS / "model.joblib")
    state["metadata"] = json.loads((ARTIFACTS / "metadata.json").read_text())
    yield
    state.clear()


app = FastAPI(
    title="Air Quality Risk Prediction (Synthetic Demo)",
    description="Learning example only; not an operational environmental alert.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pm25_today: float = Field(ge=0, le=1000)
    temperature_c: float = Field(ge=-40, le=65)
    humidity_pct: float = Field(ge=0, le=100)
    wind_kmh: float = Field(ge=0, le=250)
    region: str = Field(min_length=1, max_length=30)


class PredictionOutput(BaseModel):
    label: str
    risk_probability: float
    model_version: str
    disclaimer: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/version")
def version():
    return {"model_version": state["metadata"]["model_version"]}


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: PredictionInput):
    row = pd.DataFrame([payload.model_dump()])
    prob = float(state["model"].predict_proba(row)[0, 1])
    meta = state["metadata"]
    label = meta["positive_label"] if prob >= meta["decision_threshold"] else meta["negative_label"]
    return PredictionOutput(
        label=label,
        risk_probability=round(prob, 4),
        model_version=meta["model_version"],
        disclaimer="Synthetic demonstration; do not use for real-world health or safety decisions.",
    )
