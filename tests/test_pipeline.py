"""
Automated tests for the customer churn project.
"""

import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression

from src.data_loader import (
    clean_telco_dataframe,
    audit_data_quality,
    load_raw_data,
)
from src.preprocessing import (
    CATEGORICAL_FEATURES,
    build_preprocessor,
    build_full_pipeline,
    split_features_target,
    split_dataset,
)
from src.predict import (
    validate_customer,
    predict_customer,
)
from src.train import select_threshold
from src.evaluate import calculate_metrics


@pytest.fixture
def sample_dataset():

    records = []

    for i in range(20):

        customer = {
            "customerID": f"TEST-{i}",
            "SeniorCitizen": i % 2,
            "tenure": i + 1,
            "MonthlyCharges": 30 + i,
            "TotalCharges": (30 + i) * (i + 1),
            "Churn": "Yes" if i % 2 else "No",
        }

        for column in CATEGORICAL_FEATURES:
            customer[column] = "Yes" if i % 2 else "No"

        records.append(customer)

    return pd.DataFrame(records)


def test_load_data(sample_dataset, tmp_path):

    path = tmp_path / "test_data.csv"

    sample_dataset.to_csv(path, index=False)

    loaded = load_raw_data(path)

    assert loaded.shape == (20, 21)


def test_missing_dataset(tmp_path):

    with pytest.raises(FileNotFoundError):
        load_raw_data(tmp_path / "missing.csv")


def test_cleaning(sample_dataset):

    cleaned = clean_telco_dataframe(sample_dataset)

    assert "customerID" not in cleaned.columns

    assert set(cleaned["Churn"].unique()) == {0, 1}

    assert len(cleaned) == 20


def test_audit_missing_values(sample_dataset):

    sample_dataset.loc[0, "TotalCharges"] = np.nan

    audit = audit_data_quality(sample_dataset)

    assert audit["missing_or_invalid_total_charges"] == 1


def test_duplicate_removal(sample_dataset):

    duplicated = pd.concat([
        sample_dataset,
        sample_dataset.iloc[[0]],
    ])

    cleaned = clean_telco_dataframe(duplicated)

    assert len(cleaned) == 20


def test_preprocessing(sample_dataset):

    df = clean_telco_dataframe(sample_dataset)

    df.loc[0, "TotalCharges"] = np.nan

    X, _ = split_features_target(df)

    preprocessor = build_preprocessor()

    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == 20

    assert not np.isnan(transformed).any()


def test_unknown_category(sample_dataset):

    df = clean_telco_dataframe(sample_dataset)

    X, _ = split_features_target(df)

    preprocessor = build_preprocessor()

    preprocessor.fit(X)

    new_customer = X.iloc[[0]].copy()

    new_customer["Contract"] = "Unknown contract"

    transformed = preprocessor.transform(new_customer)

    assert transformed.shape[0] == 1

    assert not np.isnan(transformed).any()


def test_stratified_split(sample_dataset):

    df = clean_telco_dataframe(sample_dataset)

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    assert len(X_train) == 16

    assert len(X_test) == 4

    assert y_train.mean() == y_test.mean()


def test_model_training(sample_dataset):

    df = clean_telco_dataframe(sample_dataset)

    X, y = split_features_target(df)

    pipeline = build_full_pipeline(
        LogisticRegression(max_iter=1000)
    )

    pipeline.fit(X, y)

    probabilities = pipeline.predict_proba(X)

    assert probabilities.shape == (20, 2)

    assert np.allclose(
        probabilities.sum(axis=1),
        1,
    )


def test_invalid_customer(sample_dataset):

    df = clean_telco_dataframe(sample_dataset)

    X, _ = split_features_target(df)

    customer = X.iloc[0].to_dict()

    customer["MonthlyCharges"] = -100

    with pytest.raises(ValueError):
        validate_customer(customer)


def test_missing_feature(sample_dataset):

    df = clean_telco_dataframe(sample_dataset)

    X, _ = split_features_target(df)

    customer = X.iloc[0].to_dict()

    customer.pop("Contract")

    with pytest.raises(ValueError):
        validate_customer(customer)


def test_threshold_selection():

    y_true = np.array([0, 0, 1, 1])

    probabilities = np.array([
        0.1, 0.2, 0.7, 0.9
    ])

    threshold = select_threshold(
        y_true,
        probabilities,
    )

    metrics = calculate_metrics(
        y_true,
        probabilities,
        threshold,
    )

    assert metrics["f1"] == 1.0


def test_model_persistence(sample_dataset, tmp_path):

    df = clean_telco_dataframe(sample_dataset)

    X, y = split_features_target(df)

    pipeline = build_full_pipeline(
        LogisticRegression(max_iter=1000)
    )

    pipeline.fit(X, y)

    path = tmp_path / "test_model.joblib"

    artifact = {
        "model": pipeline,
        "model_name": "Logistic Regression",
        "threshold": 0.5,
    }

    joblib.dump(artifact, path)

    loaded = joblib.load(path)

    assert np.allclose(
        pipeline.predict_proba(X),
        loaded["model"].predict_proba(X),
    )

    result = predict_customer(
        X.iloc[0].to_dict(),
        model_path=path,
    )

    assert 0 <= result["churn_probability"] <= 1

    assert result["prediction"] in [
        "Churn",
        "Retained",
    ]