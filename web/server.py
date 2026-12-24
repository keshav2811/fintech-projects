"""One web app for all three projects. The page is at /, API docs at /docs.

It extends the ledger API with routes for the two models.
"""
import importlib.util
import sys
from pathlib import Path
from typing import Annotated, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "3-payments-ledger-api"))
from app.main import app  # noqa: E402


def _load(name, path):
    """Both models have a file called train.py, so load each under its own name."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


credit = _load("credit_train", ROOT / "1-credit-risk-model" / "train.py")
fraud = _load("fraud_train", ROOT / "2-fraud-detection-model" / "train.py")
credit_model = joblib.load(credit.HERE / "model.joblib")
fraud_saved = joblib.load(fraud.HERE / "model.joblib")
fraud_test = dict(np.load(fraud.HERE / "test_scores.npz"))
fraud_sample = pd.read_csv(fraud.HERE / "sample_transactions.csv")


class Application(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    age: int = Field(ge=18, le=100)
    income: float = Field(ge=1000, le=1e8)
    home: Literal["RENT", "OWN", "MORTGAGE", "OTHER"]
    years_in_job: float = Field(ge=0, le=80)
    purpose: Literal["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL",
                     "PERSONAL", "VENTURE"]
    amount: float = Field(ge=100, le=1e7)
    prior_default: bool
    credit_history_years: float = Field(ge=0, le=80)


@app.post("/api/credit/score", tags=["credit risk"])
def credit_score(a: Application):
    row = credit.add_features(pd.DataFrame([{
        "person_age": a.age, "person_income": a.income, "person_home_ownership": a.home,
        "person_emp_length": a.years_in_job, "loan_intent": a.purpose, "loan_amnt": a.amount,
        "loan_percent_income": a.amount / a.income,
        "cb_person_default_on_file": "Y" if a.prior_default else "N",
        "cb_person_cred_hist_length": a.credit_history_years}]))
    p = float(credit_model.predict_proba(row)[0, 1])
    return {"default_probability": p, "score": round(float(credit.to_score(p)))}


@app.get("/api/fraud/threshold", tags=["fraud"])
def fraud_threshold(threshold: Annotated[float, Query(ge=0, le=1)] = fraud_saved["threshold"]):
    """Results on the unseen test period at any alert threshold."""
    t = fraud_test
    return {**fraud.evaluate(t["y"], t["amount"], t["p"], threshold),
            "transactions": len(t["y"]), "review_cost": fraud.REVIEW_COST,
            "cost_with_no_model": float(t["amount"][t["y"] == 1].sum())}


@app.get("/api/fraud/random", tags=["fraud"])
def fraud_random():
    """Score one real transaction the model never trained on."""
    row = fraud_sample.sample(1)
    p = float(fraud_saved["model"].predict_proba(fraud.features(row))[0, 1])
    return {"amount": float(row["Amount"].iloc[0]), "fraud_score": p,
            "flagged": p >= fraud_saved["threshold"],
            "actually_fraud": bool(row["Class"].iloc[0])}


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
