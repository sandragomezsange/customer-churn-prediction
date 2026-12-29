"""
Customer Churn Prediction
Module: Data Loading and Cleaning

Loads, validates, audits and cleans the IBM Telco
Customer Churn dataset.
"""

from pathlib import Path
import json

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

TARGET_COLUMN = "Churn"

EXPECTED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]


def load_raw_data(path=DATA_PATH):
    """Load the original dataset and validate its schema."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(path)

    missing_columns = set(EXPECTED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    print(f"Dataset loaded successfully: {df.shape}")

    return df


def audit_data_quality(df):
    """Return a summary of dataset quality."""

    total_charges = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_customer_ids": int(
            df["customerID"].duplicated().sum()
        ),
        "missing_values": {
            column: int(value)
            for column, value in df.isna().sum().items()
        },
        "missing_or_invalid_total_charges": int(
            total_charges.isna().sum()
        ),
        "target_distribution": {
            str(label): int(count)
            for label, count in
            df[TARGET_COLUMN].value_counts().items()
        },
    }


def clean_telco_dataframe(df):
    """Clean the dataset without fitting preprocessing steps."""

    df = df.copy()

    # Remove exact duplicate records
    df = df.drop_duplicates()

    # Validate customer identifiers
    if df["customerID"].isna().any():
        raise ValueError("Missing customer identifiers.")

    if df["customerID"].duplicated().any():
        raise ValueError("Conflicting customer records.")

    # Convert numerical features
    numerical_columns = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
    ]

    for column in numerical_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    # Validate the target variable
    if not df[TARGET_COLUMN].isin(["Yes", "No"]).all():
        raise ValueError("Invalid target values detected.")

    # Encode the target variable
    df[TARGET_COLUMN] = (
        df[TARGET_COLUMN]
        .map({"Yes": 1, "No": 0})
        .astype(int)
    )

    # Remove the customer identifier
    df = df.drop(columns=["customerID"])

    return df.reset_index(drop=True)


def main():
    """Run the data loading and cleaning workflow."""

    raw_df = load_raw_data()

    audit = audit_data_quality(raw_df)

    print("\nDATA QUALITY REPORT")
    print(json.dumps(audit, indent=4))

    clean_df = clean_telco_dataframe(raw_df)

    print("\nCLEANED DATASET")
    print(f"Shape: {clean_df.shape}")

    print("\nTARGET DISTRIBUTION")
    print(clean_df[TARGET_COLUMN].value_counts())

    print("\nFIRST FIVE ROWS")
    print(clean_df.head())

    print("\nData loading and cleaning completed successfully.")


if __name__ == "__main__":
    main()
    