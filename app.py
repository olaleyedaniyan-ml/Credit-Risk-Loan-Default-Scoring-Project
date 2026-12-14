from pathlib import Path
from typing import Optional
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "credit_risk_model.joblib"

if not MODEL_PATH.exists():
    raise RuntimeError(
        "Model file is missing. Run 'python train_model.py' before starting the API."
    )

package = joblib.load(MODEL_PATH)
model = package["model"]
threshold = float(package["threshold"])
features = package["features"]
model_name = package.get("model_name", "unknown")

app = FastAPI(
    title="Credit Risk Prediction API",
    description="Predicts adverse loan risk from application-time borrower and loan information.",
    version="1.0.0",
)


class LoanApplication(BaseModel):
    model_config = ConfigDict(extra="forbid")

    emp_length: Optional[float] = Field(default=None, ge=0)
    state: str = Field(min_length=2)
    homeownership: str
    verified_income: str
    effective_income: float = Field(gt=0)
    effective_dti: float
    delinq_2y: int = Field(ge=0)
    inquiries_last_12m: int = Field(ge=0)
    total_credit_lines: int = Field(ge=0)
    open_credit_lines: int = Field(ge=0)
    accounts_opened_24m: int = Field(ge=0)
    account_never_delinq_percent: float = Field(ge=0, le=100)
    public_record_risk: float = Field(ge=0)
    loan_purpose: str
    application_type: str
    loan_amount: float = Field(gt=0)
    loan_to_income: float = Field(ge=0)
    credit_utilisation: float = Field(ge=0)
    open_account_ratio: float = Field(ge=0)
    credit_history_years: float = Field(ge=0)
    term: int = Field(gt=0)
    installment: float = Field(gt=0)


class PredictionResponse(BaseModel):
    credit_risk_prediction: int
    risk_label: str
    risk_probability: float
    threshold: float
    model_name: str


@app.get("/")
def root():
    return {"message": "Credit Risk Prediction API", "docs": "/docs"}


@app.get("/healthz")
def health():
    return {"status": "ok", "model_loaded": True}


@app.post("/predict", response_model=PredictionResponse)
def predict_loan_risk(application: LoanApplication):
    try:
        payload = application.model_dump()
        data = pd.DataFrame([[payload[name] for name in features]], columns=features)
        probability = float(model.predict_proba(data)[:, 1][0])
        prediction = int(probability >= threshold)
        return PredictionResponse(
            credit_risk_prediction=prediction,
            risk_label="higher risk" if prediction else "lower risk",
            risk_probability=round(probability, 6),
            threshold=round(threshold, 6),
            model_name=model_name,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc
