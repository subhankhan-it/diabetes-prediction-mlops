import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).parent
model = joblib.load(ROOT / "models/best_model.joblib")
info = json.loads((ROOT / "models/model_info.json").read_text())
FEATURES = info["features"]
LOG_FILE = ROOT / "logs/predictions.csv"

app = FastAPI(title="Diabetes Prediction API", description="Educational project, not a medical diagnosis.")


class Person(BaseModel):
    Gender: Literal["female", "male"]
    Age: int = Field(ge=20, le=100)
    BMI: float = Field(ge=12, le=85)
    PhysActive: Literal["Yes", "No"]
    Smoke100: Literal["Yes", "No"]
    BPSysAve: Optional[float] = Field(None, ge=70, le=250)
    BPDiaAve: Optional[float] = Field(None, ge=30, le=150)
    TotChol: Optional[float] = Field(None, ge=1, le=15)
    DirectChol: Optional[float] = Field(None, ge=0.2, le=5)

    @model_validator(mode="after")
    def check_blood_pressure(self):
        if self.BPSysAve and self.BPDiaAve and self.BPSysAve <= self.BPDiaAve:
            raise ValueError("Systolic BP must be higher than diastolic BP")
        return self


def write_log(status, values=None, prediction="", probability=""):
    LOG_FILE.parent.mkdir(exist_ok=True)
    is_new = not LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["time", "status", "model_version", *FEATURES, "prediction", "probability"])
        row = [(values or {}).get(c, "") for c in FEATURES]
        writer.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), status,
                         info["model_version"], *row, prediction, probability])


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, exc: RequestValidationError):
    write_log("invalid_input")
    return await request_validation_exception_handler(request, exc)


@app.get("/health")
def health():
    return {"status": "ok", "model": info["algorithm"], "model_version": info["model_version"]}


@app.post("/predict")
def predict(person: Person):
    values = person.model_dump()
    values["Gender"] = {"female": 0, "male": 1}[values["Gender"]]
    for col in ["PhysActive", "Smoke100"]:
        values[col] = {"No": 0, "Yes": 1}[values[col]]
    row = pd.DataFrame([values])[FEATURES].astype(float)

    prediction = int(model.predict(row)[0])
    probability = round(float(model.predict_proba(row)[0, 1]), 3)
    write_log("ok", values, prediction, probability)
    return {
        "prediction": prediction,
        "result": "Higher diabetes risk" if prediction == 1 else "Lower diabetes risk",
        "probability": probability,
        "threshold": info["threshold"],
        "model_version": info["model_version"],
        "note": "Educational project, not a medical diagnosis.",
    }
