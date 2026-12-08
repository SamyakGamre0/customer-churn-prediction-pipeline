"""FastAPI inference service for customer churn prediction."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import engineer_features

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"


class CustomerInput(BaseModel):
    """Raw customer attributes accepted by the churn prediction endpoint."""

    tenure: int = Field(..., ge=0, description="Customer tenure in months.")
    MonthlyCharges: float = Field(..., ge=0.0, description="Current monthly charge.")
    TotalCharges: float = Field(..., ge=0.0, description="Cumulative charges to date.")
    Contract: str = Field(..., min_length=1, description="Contract term type.")
    PaymentMethod: str = Field(..., min_length=1, description="Customer payment method.")
    InternetService: str = Field(..., min_length=1, description="Internet service type.")
    TechSupport: str = Field(..., min_length=1, description="Tech support subscription status.")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "tenure": 12,
                "MonthlyCharges": 79.85,
                "TotalCharges": 958.20,
                "Contract": "Month-to-month",
                "PaymentMethod": "Electronic check",
                "InternetService": "Fiber optic",
                "TechSupport": "No",
            }
        }
    )


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    model_loaded: bool


class PredictionResponse(BaseModel):
    """Churn prediction response payload."""

    churn_prediction: int
    churn_probability: float
    risk_segment: Literal["High Risk", "Medium Risk", "Low Risk"]


def assign_risk_segment(probability: float) -> Literal["High Risk", "Medium Risk", "Low Risk"]:
    """Map churn probability to an actionable risk tier."""
    if probability >= 0.7:
        return "High Risk"
    if probability >= 0.3:
        return "Medium Risk"
    return "Low Risk"


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load the serialized Scikit-Learn pipeline once on startup."""
    application.state.model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    yield
    application.state.model = None


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Production REST API for predicting customer churn risk.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service health and model availability status."""
    model_loaded = getattr(app.state, "model", None) is not None
    return HealthResponse(
        status="healthy" if model_loaded else "unhealthy",
        model_loaded=model_loaded,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_churn(customer: CustomerInput) -> PredictionResponse:
    """Apply feature engineering and predict customer churn probability and risk segment."""
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Prediction model is not loaded.")

    raw_df = pd.DataFrame([customer.model_dump()])
    features_df = engineer_features(raw_df)

    churn_prediction = int(model.predict(features_df)[0])
    churn_probability = round(float(model.predict_proba(features_df)[0, 1]), 4)
    risk_segment = assign_risk_segment(churn_probability)

    return PredictionResponse(
        churn_prediction=churn_prediction,
        churn_probability=churn_probability,
        risk_segment=risk_segment,
    )

