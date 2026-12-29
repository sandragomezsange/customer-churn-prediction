"""
Customer Churn Prediction
Module: Data Preprocessing

Implements feature preprocessing, stratified data splitting
and reusable machine learning pipelines.
"""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import (
    EXPECTED_COLUMNS,
    TARGET_COLUMN,
    load_raw_data,
    clean_telco_dataframe,
)


RANDOM_STATE = 42

TEST_SIZE = 0.20


# Numerical features
NUMERICAL_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]


# Categorical features
CATEGORICAL_FEATURES = [
    column
    for column in EXPECTED_COLUMNS
    if column not in NUMERICAL_FEATURES
    and column not in ["customerID", TARGET_COLUMN]
]


def split_features_target(df):
    """Separate predictor variables from the target."""

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    return X, y


def split_dataset(X, y, test_size=TEST_SIZE):
    """Create stratified training and testing datasets."""

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def build_preprocessor():
    """Create numerical and categorical preprocessing pipelines."""

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    return preprocessor


def build_full_pipeline(model):
    """Combine preprocessing and a machine learning model."""

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )


def main():
    """Validate the preprocessing workflow."""

    raw_df = load_raw_data()
    df = clean_telco_dataframe(raw_df)

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = split_dataset(
        X, y
    )

    print("\nDATASET SPLIT")
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples: {X_test.shape[0]}")

    print("\nFEATURES")
    print(f"Numerical features: {len(NUMERICAL_FEATURES)}")
    print(f"Categorical features: {len(CATEGORICAL_FEATURES)}")

    print("\nTRAINING TARGET DISTRIBUTION")
    print(y_train.value_counts(normalize=True))

    print("\nTEST TARGET DISTRIBUTION")
    print(y_test.value_counts(normalize=True))

    preprocessor = build_preprocessor()

    # Fit preprocessing only on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform test data without fitting again
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    print("\nPROCESSED DATA")
    print(f"Training shape: {X_train_processed.shape}")
    print(f"Testing shape: {X_test_processed.shape}")

    processed_df = pd.DataFrame(
        X_train_processed,
        columns=feature_names,
    )

    print("\nPROCESSED FEATURES PREVIEW")
    print(processed_df.head())

    print("\nMISSING VALUES AFTER PREPROCESSING")
    print(processed_df.isna().sum().sum())

    print("\nPreprocessing completed successfully.")


if __name__ == "__main__":
    main()