import os
import pickle
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from src.train import ARTIFACT_DIR, DEFAULT_TRACKING_URI, EXPERIMENT_NAME

# Minimum acceptable R2 score for XGBoost (n_estimators=100, max_depth=3 -> ~0.79)
MIN_R2_THRESHOLD = 0.75


def test_model_artifact_exists_and_predicts():
    """Dimension 3A: Guarantees artifacts/model.pkl exists and serves raw JSON features."""
    model_path = ARTIFACT_DIR / "model.pkl"
    assert model_path.exists(), f"Missing artifact: {model_path}. Run 'python -m src.train' first."

    with open(model_path, "rb") as f:
        pipeline = pickle.load(f)

    # Sample raw California house (exact payload used in Week 6 FastAPI & Week 8 k3d)
    sample_house = pd.DataFrame([{
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.9841,
        "AveBedrms": 1.0238,
        "Population": 322.0,
        "AveOccup": 2.5556,
        "Latitude": 37.88,
        "Longitude": -122.23,
    }])

    prediction = float(pipeline.predict(sample_house)[0])
    assert 0.1 < prediction < 10.0, f"Unrealistic prediction value: {prediction:.4f}"


def test_mlflow_accuracy_threshold():
    """Dimension 3B: Interrogates MLflow API and blocks PR if R2 drops below 0.75."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None, f"MLflow experiment '{EXPERIMENT_NAME}' not found!"

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
        max_results=1,
    )
    assert len(runs) > 0, "No MLflow runs found! Training must run before threshold validation."

    metrics = runs[0].data.metrics
    assert "r2_score" in metrics, "Metric 'r2_score' was not logged to MLflow!"

    score = metrics["r2_score"]
    assert score >= MIN_R2_THRESHOLD, (
        f"CI GATE REJECTED: Model R2 score ({score:.4f}) is below threshold ({MIN_R2_THRESHOLD})!"
    )
    print(f"PASS: Latest MLflow run cleared the gate with R2 = {score:.4f}")
