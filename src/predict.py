"""
Customer Churn Prediction
Module: Customer Inference
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
)
from src.train import MODEL_PATH


def validate_customer(customer):
    """Validate a customer record before inference."""

    expected = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

    missing = set(expected) - set(customer)
    unexpected = set(customer) - set(expected)

    if missing:
        raise ValueError(
            f"Missing features: {sorted(missing)}"
        )

    if unexpected:
        raise ValueError(
            f"Unexpected features: {sorted(unexpected)}"
        )

    df = pd.DataFrame([customer])

    for column in NUMERICAL_FEATURES:

        if customer[column] is None:

            if column != "TotalCharges":
                raise ValueError(
                    f"{column} cannot be missing."
                )

            df[column] = np.nan
            continue

        try:
            value = float(customer[column])
        except (ValueError, TypeError):
            raise ValueError(
                f"{column} must be numerical."
            )

        if not np.isfinite(value) or value < 0:
            raise ValueError(
                f"Invalid value in {column}."
            )

        if column == "SeniorCitizen" and value not in [0, 1]:
            raise ValueError(
                "SeniorCitizen must be 0 or 1."
            )

        if column == "tenure" and not value.is_integer():
            raise ValueError(
                "Tenure must be a whole number."
            )

        df[column] = value

    for column in CATEGORICAL_FEATURES:

        value = customer[column]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{column} must be a non-empty string."
            )

    return df[expected]


def predict_customer(customer, model_path=MODEL_PATH):

    # Load only trusted, locally trained model artifacts.
    artifact = joblib.load(model_path)

    model = artifact["model"]
    threshold = artifact["threshold"]

    customer_df = validate_customer(customer)

    probability = float(
        model.predict_proba(customer_df)[0, 1]
    )

    prediction = int(probability >= threshold)

    return {
        "model": artifact["model_name"],
        "churn_probability": round(probability, 4),
        "decision_threshold": round(threshold, 4),
        "prediction": (
            "Churn" if prediction else "Retained"
        ),
    }


def main():

    parser = argparse.ArgumentParser(
        description="Predict customer churn."
    )

    parser.add_argument(
        "--input-file",
        required=True,
        type=Path,
        help="Path to a JSON customer record.",
    )

    args = parser.parse_args()

    with open(
        args.input_file,
        encoding="utf-8-sig",
    ) as file:
        customer = json.load(file)

    result = predict_customer(customer)

    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()