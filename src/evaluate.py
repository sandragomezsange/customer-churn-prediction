"""
Customer Churn Prediction
Module: Model Evaluation and Visualization
"""

import hashlib
import json
import joblib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
from sklearn.inspection import permutation_importance

from src.data_loader import (
    DATA_PATH,
    PROJECT_ROOT,
    load_raw_data,
    clean_telco_dataframe,
)
from src.preprocessing import (
    split_features_target,
    split_dataset,
    RANDOM_STATE,
)
from src.train import MODEL_PATH, METRICS_PATH


FIGURES_PATH = PROJECT_ROOT / "results" / "figures"


def calculate_metrics(y_true, probabilities, threshold=0.5):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),
        "average_precision": average_precision_score(
            y_true, probabilities
        ),
    }


def save_plot(filename):

    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(
        FIGURES_PATH / filename,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()


def evaluate_models():

    METRICS_PATH.mkdir(parents=True, exist_ok=True)

    artifact = joblib.load(MODEL_PATH)

    current_hash = hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest()

    if current_hash != artifact["dataset_sha256"]:
        raise ValueError(
            "Dataset changed after training. Retrain models."
        )

    df = clean_telco_dataframe(load_raw_data())

    X, y = split_features_target(df)

    _, X_test, _, y_test = split_dataset(X, y)

    records = []

    for name, model in (
        artifact["candidate_models"].items()
    ):

        probabilities = model.predict_proba(X_test)[:, 1]

        metrics = calculate_metrics(
            y_test,
            probabilities,
            threshold=0.5,
        )

        records.append({
            "Model": name,
            **metrics,
        })

    comparison = pd.DataFrame(records)

    comparison.to_csv(
        METRICS_PATH / "model_comparison.csv",
        index=False,
    )

    print("\nTEST COMPARISON AT THRESHOLD 0.5")
    print(comparison.round(4).to_string(index=False))

    # Visual comparison at a common threshold.
    comparison.set_index("Model")[
        ["precision", "recall", "f1", "roc_auc"]
    ].plot(
        kind="bar",
        figsize=(11, 6),
        colormap="viridis",
    )

    plt.title("Machine Learning Model Comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=15)

    save_plot("model_comparison.png")

    # Final evaluation of the preselected model.
    model = artifact["model"]
    threshold = artifact["threshold"]

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    final_metrics = calculate_metrics(
        y_test,
        probabilities,
        threshold,
    )

    final_metrics["Model"] = artifact["model_name"]

    final_metrics["majority_baseline_accuracy"] = float(
        (y_test == 0).mean()
    )

    final_metrics["test_churn_rate"] = float(y_test.mean())

    with open(
        METRICS_PATH / "final_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(final_metrics, file, indent=4)

    pd.DataFrame([final_metrics]).to_csv(
        METRICS_PATH / "selected_model_evaluation.csv",
        index=False,
    )

    # Confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=["Retained", "Churned"],
        cmap="Blues",
    )

    plt.title("Selected Model - Confusion Matrix")

    save_plot("confusion_matrix.png")

    # ROC curve
    RocCurveDisplay.from_predictions(
        y_test,
        probabilities,
        name=artifact["model_name"],
    )

    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.title("Receiver Operating Characteristic")

    save_plot("roc_curve.png")

    # Precision-recall curve
    PrecisionRecallDisplay.from_predictions(
        y_test,
        probabilities,
        name=artifact["model_name"],
    )

    plt.axhline(
        y_test.mean(),
        linestyle="--",
        color="gray",
        label="Churn prevalence",
    )

    plt.legend()
    plt.title("Precision-Recall Curve")

    save_plot("precision_recall_curve.png")

    # Permutation importance on held-out data.
    importance = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    importance_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": importance.importances_mean,
        "Std": importance.importances_std,
    }).sort_values(
        "Importance",
        ascending=False,
    )

    importance_df.to_csv(
        METRICS_PATH / "feature_importance.csv",
        index=False,
    )

    top_features = (
        importance_df.head(10)
        .sort_values("Importance")
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        top_features["Feature"],
        top_features["Importance"],
        xerr=top_features["Std"],
        color="#2563EB",
    )

    plt.title("Permutation Feature Importance")
    plt.xlabel("Decrease in Average Precision")

    save_plot("feature_importance.png")

    print("\nFINAL MODEL METRICS")
    print(json.dumps(final_metrics, indent=4))
    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    evaluate_models()