import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.data_prep import EXPECTED_FEATURES

# Resolve model path dynamically (overrideable via MODEL_PATH env var in Docker/K8s)
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "artifacts" / "model.pkl")))

# In-memory store for our loaded scikit-learn Pipeline (StandardScaler + XGBRegressor)
ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model artifact ONCE into RAM at startup (NEVER inside /predict!)."""
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            ml_models["pipeline"] = pickle.load(f)
        print(f"Model pipeline successfully loaded into RAM from {MODEL_PATH}")
    else:
        print(f"WARNING: Model artifact not found at {MODEL_PATH}")
        ml_models["pipeline"] = None
    yield
    ml_models.clear()


app = FastAPI(
    title="War Room Real Estate Pricing API",
    description="Production XGBoost Pipeline inference microservice for California Housing prices.",
    version="1.0.0",
    lifespan=lifespan,
)


class HousingFeatures(BaseModel):
    """Strict Pydantic v2 contract validating all 8 raw California Housing features."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.9841,
                "AveBedrms": 1.0238,
                "Population": 322.0,
                "AveOccup": 2.5556,
                "Latitude": 37.88,
                "Longitude": -122.23,
            }
        }
    )

    MedInc: float = Field(..., gt=0, description="Median income in block group (tens of thousands USD)")
    HouseAge: float = Field(..., ge=0, description="Median house age in block group (years)")
    AveRooms: float = Field(..., gt=0, description="Average number of rooms per household")
    AveBedrms: float = Field(..., gt=0, description="Average number of bedrooms per household")
    Population: float = Field(..., gt=0, description="Block group population")
    AveOccup: float = Field(..., gt=0, description="Average number of household members")
    Latitude: float = Field(..., ge=-90, le=90, description="Block group latitude")
    Longitude: float = Field(..., ge=-180, le=180, description="Block group longitude")


@app.get("/health")
def health_check():
    """Readiness probe verifying both server liveness and model weights in RAM."""
    model_loaded = ml_models.get("pipeline") is not None
    if not model_loaded:
        raise HTTPException(
            status_code=503,
            detail=f"Model artifact not loaded from {MODEL_PATH}",
        )
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_path": str(MODEL_PATH),
    }


@app.post("/predict")
def predict_price(features: HousingFeatures):
    """Serve real-time house price predictions in milliseconds directly from RAM."""
    pipeline = ml_models.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model pipeline is not available")

    # Enforce exact feature column order expected by the Week 5 Pipeline
    input_df = pd.DataFrame([features.model_dump()])[EXPECTED_FEATURES]
    prediction = float(pipeline.predict(input_df)[0])

    return {
        "predicted_house_value": round(prediction, 4),
        "estimated_price_usd": round(prediction * 100_000, 2),
        "currency_unit": "100k USD",
        "model_version": "xgboost-pipeline-v1",
    }
