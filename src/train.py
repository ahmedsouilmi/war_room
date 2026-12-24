import os
import pickle
from pathlib import Path

import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.data_prep import load_and_split_data

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
EXPERIMENT_NAME = "California_Housing_XGBoost"

# Cross-platform absolute SQLite URI (overrideable via env var in Week 6 Docker Compose)
DEFAULT_TRACKING_URI = f"sqlite:///{(BASE_DIR / 'mlruns.db').as_posix()}"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)


def build_pipeline(n_estimators: int = 100, max_depth: int = 3, learning_rate: float = 0.1) -> Pipeline:
    """Bundles feature scaling and XGBoost into one leak-free serving-ready Pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[("scaler", StandardScaler(), ["MedInc", "HouseAge"])],
        remainder="passthrough",
    )
    regressor = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=42,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])


def train_and_save_model() -> float:
    """Trains the Pipeline, logs Params/Metrics/Model to MLflow, and saves artifacts/model.pkl."""
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = load_and_split_data()

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    params = {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1}

    with mlflow.start_run():
        mlflow.log_params(params)

        pipeline = build_pipeline(**params)
        pipeline.fit(X_train, y_train)

        score = float(pipeline.score(X_test, y_test))
        mlflow.log_metric("r2_score", score)

        # Log full scikit-learn Pipeline to MLflow
        mlflow.sklearn.log_model(sk_model=pipeline, artifact_path="model")

        # Save local pickle artifact for DVC (W3), FastAPI (W6), and Kubernetes (W8)
        model_path = ARTIFACT_DIR / "model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(pipeline, f)

        print(f"Training complete | R2 Score: {score:.4f} | Saved to: {model_path}")
        return score


if __name__ == "__main__":
    train_and_save_model()
