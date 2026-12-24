from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Dynamic relative paths (works identically on Windows, macOS, Linux, and Docker)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "california_housing_raw.csv"

EXPECTED_FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]
TARGET_COLUMN = "MedHouseVal"


def ensure_data_exists() -> Path:
    """Ensures the dataset exists locally (auto-bootstrap inside clean CI workspaces)."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        print(f"Dataset not found at {DATA_PATH}. Bootstrapping California Housing CSV...")
        from sklearn.datasets import fetch_california_housing
        dataset = fetch_california_housing(as_frame=True)
        dataset.frame.to_csv(DATA_PATH, index=False)
        print(f"Dataset created at {DATA_PATH} ({len(dataset.frame)} rows).")
    return DATA_PATH


def load_raw_dataframe() -> pd.DataFrame:
    """Loads the raw California Housing dataset as a pandas DataFrame."""
    path = ensure_data_exists()
    return pd.read_csv(path)


def load_and_split_data(test_size: float = 0.2, random_state: int = 42):
    """Splits raw features and target cleanly (scaling happens inside the Pipeline)."""
    df = load_raw_dataframe()
    X = df[EXPECTED_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te = load_and_split_data()
    print(f"Train shape: {X_tr.shape} | Test shape: {X_te.shape}")
