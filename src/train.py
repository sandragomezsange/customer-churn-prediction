"""
Customer Churn Prediction
Module: Model Training and Selection
"""

import hashlib
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.metrics import precision_recall_curve

from src.data_loader import (
    DATA_PATH,
    PROJECT_ROOT,
    load_raw_data,
    clean_telco_dataframe,
)
from src.preprocessing import (
    RANDOM_STATE,
    split_features_target,
    split_dataset,
    build_full_pipeline,
)


MODELS_PATH = PROJECT_ROOT / "models"
METRICS_PATH = PROJECT_ROOT / "results" / "metrics"

MODEL_PATH = MODELS_PATH / "best_churn_model.joblib"


def get_model_configurations():

    return {
        "Logistic Regression": (
            LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
            {
                "model__C": [0.1, 1, 10],
            },
        ),

        "Decision Tree": (
            DecisionTreeClassifier(
                random_state=RANDOM_STATE,
            ),
            {
                "model__max_depth": [3, 5, 8],
                "model__min_samples_leaf": [10, 30],
            },
        ),

        "Random Forest": (
            RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [5, 10],
                "model__min_samples_leaf": [5, 15],
            },
        ),

        "Gradient Boosting": (
            GradientBoostingClassifier(
                random_state=RANDOM_STATE,
            ),
            {
                "model__n_estimators": [100, 150],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [2, 3],
            },
        ),
    }


def select_threshold(y_true, probabilities):
    """Select the threshold maximizing validation F1."""

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
    )

    precision = precision[:-1]
    recall = recall[:-1]

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )

    best_index = int(np.argmax(f1))

    return float(thresholds[best_index])


def train_and_select_model():

    MODELS_PATH.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.mkdir(parents=True, exist_ok=True)

    df = clean_telco_dataframe(load_raw_data())

    X, y = split_features_target(df)

    X_train, _, y_train, _ = split_dataset(X, y)

    # Independent validation subset for threshold selection.
    X_dev, X_val, y_dev, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }

    trained_models = {}
    records = []

    for name, (model, parameters) in (
        get_model_configurations().items()
    ):

        print(f"\nTraining {name}...")

        pipeline = build_full_pipeline(model)

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameters,
            scoring=scoring,
            refit="average_precision",
            cv=cv,
            n_jobs=1,
            error_score="raise",
        )

        search.fit(X_dev, y_dev)

        trained_models[name] = search.best_estimator_

        index = search.best_index_

        record = {"Model": name}

        for metric in scoring:
            record[metric] = float(
                search.cv_results_[
                    f"mean_test_{metric}"
                ][index]
            )

        record["BestParameters"] = str(
            search.best_params_
        )

        records.append(record)

        print(
            "Best CV Average Precision:",
            round(search.best_score_, 4),
        )

    comparison = (
        pd.DataFrame(records)
        .sort_values(
            "average_precision",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    best_name = comparison.iloc[0]["Model"]

    best_model = trained_models[best_name]

    validation_probabilities = (
        best_model.predict_proba(X_val)[:, 1]
    )

    threshold = select_threshold(
        y_val,
        validation_probabilities,
    )

    dataset_hash = hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest()

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "threshold": threshold,
        "candidate_models": trained_models,
        "dataset_sha256": dataset_hash,
    }

    joblib.dump(artifact, MODEL_PATH)

    comparison.to_csv(
        METRICS_PATH / "cv_comparison.csv",
        index=False,
    )

    print("\nCROSS-VALIDATION RESULTS")
    print(comparison.to_string(index=False))

    print(f"\nSelected model: {best_name}")
    print(f"Validation threshold: {threshold:.4f}")
    print(f"Model saved to: {MODEL_PATH}")

    return artifact


if __name__ == "__main__":
    train_and_select_model()
    