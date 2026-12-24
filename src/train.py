import pickle
import mlflow
import mlflow.xgboost
from pathlib import Path
from xgboost import XGBRegressor
from data_prep import load_and_split_data

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"


def train_and_save_model():
    """Train the XGBoost model, log to MLflow, and save it locally."""
    ARTIFACT_DIR.mkdir(exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_split_data()

    # 1. SET THE TRACKING URI (local SQLite for this sprint)
    mlflow.set_tracking_uri("sqlite:///mlruns.db")
    mlflow.set_experiment("California_Housing_XGBoost")

    # 2. START THE MLFLOW RUN
    with mlflow.start_run():
        print("Training XGBoost Regressor...")

        # Define params
        params = {"n_estimators": 100, "max_depth": 3}

        # 3. LOG PARAMETERS
        mlflow.log_params(params)

        model = XGBRegressor(**params)
        model.fit(X_train, y_train)

        score = model.score(X_test, y_test)
        print(f"Model R2 Score on Test Set: {score:.4f}")

        # 4. LOG METRICS
        mlflow.log_metric("r2_score", score)

        # 5. LOG THE ARTIFACT (Model) in XGBoost flavor
        mlflow.xgboost.log_model(model, artifact_path="models")

    # Keep the local artifact save (DVC pointer + Dockerfile CMD depend on it)
    model_path = ARTIFACT_DIR / "model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"Model successfully saved to: {model_path}")


if __name__ == "__main__":
    train_and_save_model()
