"""Fraud scoring service: one payment in, one fraud score out."""
import csv
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException

MODEL_DIR = Path(__file__).parent / "model"   # copied in by notebook 02
model = mlflow.sklearn.load_model(str(MODEL_DIR))
FEATURES = list(model.feature_names_in_)        # the 30 input columns

LOG_FILE = Path(__file__).parent / "logs" / "requests.csv"   # the "diary"

app = FastAPI(title="fraud-detector")


def log_request(payment, fraud_score):
    """Append one line to the diary: when, the 30 inputs, and the score."""
    LOG_FILE.parent.mkdir(exist_ok=True)
    is_new_file = not LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new_file:
            writer.writerow(["timestamp"] + FEATURES + ["fraud_score"])
        row = [datetime.now(timezone.utc).isoformat()]
        for name in FEATURES:
            row.append(payment[name])
        row.append(fraud_score)
        writer.writerow(row)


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
    log_request(payment, round(fraud_score, 6))
    return {"fraud_score": round(fraud_score, 6)}
