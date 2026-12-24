from src.data_prep import (
    EXPECTED_FEATURES,
    TARGET_COLUMN,
    load_and_split_data,
    load_raw_dataframe,
)


def test_dataset_schema_columns():
    """Dimension 2: Ensures all 8 feature columns + target column exist."""
    df = load_raw_dataframe()
    expected_all = EXPECTED_FEATURES + [TARGET_COLUMN]
    for col in expected_all:
        assert col in df.columns, f"Schema violation: missing required column '{col}'"


def test_no_missing_values_and_no_silent_row_drop():
    """Dimension 2: Rejects NULL corruption and catches Pod 4's silent 20% row drop."""
    df = load_raw_dataframe()
    assert df.isnull().sum().sum() == 0, "Data corruption: unexpected NULL values detected!"
    assert len(df) >= 15000, f"Silent row drop detected! Expected >=15000 rows, found {len(df)}"


def test_train_test_split_integrity():
    """Dimension 1: Verifies 80/20 split logic and exact 8 feature dimensions."""
    X_train, X_test, y_train, y_test = load_and_split_data(test_size=0.2, random_state=42)
    assert X_train.shape[1] == 8, f"Expected 8 features, got {X_train.shape[1]}"
    assert X_test.shape[1] == 8, f"Expected 8 features, got {X_test.shape[1]}"
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)
    assert len(X_train) > len(X_test), "Train set must be larger than test set (80/20 split)"
