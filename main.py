"""Fraud scoring service: one payment in, one fraud score out."""
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException

MODEL_DIR = Path(__file__).parent / "model"   # copied in by notebook 02
model = mlflow.sklearn.load_model(str(MODEL_DIR))
FEATURES = list(model.feature_names_in_)        # the 30 input columns

app = FastAPI(title="fraud-detector")


@app.get("/health")
def health():
    return {"status": "ok", "inputs": len(FEATURES)}


def missing_inputs(payment):
    missing = []
    for name in FEATURES:
        if name not in payment:
            missing.append(name)
    return missing


@app.post("/score")
def score(payment: dict):
    missing = missing_inputs(payment)
    if len(missing) > 0:
        raise HTTPException(422, "missing inputs: " + ", ".join(missing))
    row = pd.DataFrame([payment])[FEATURES]
    fraud_score = float(model.predict_proba(row)[0, 1])
    return {"fraud_score": round(fraud_score, 6)}
