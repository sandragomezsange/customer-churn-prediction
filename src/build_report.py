"""
Generate a business insights report from actual model results.
"""

import json
import pandas as pd

from src.data_loader import (
    PROJECT_ROOT,
    load_raw_data,
    clean_telco_dataframe,
)
from src.preprocessing import (
    split_features_target,
    split_dataset,
)


def main():

    metrics_path = PROJECT_ROOT / "results" / "metrics"

    with open(
        metrics_path / "final_metrics.json",
        encoding="utf-8",
    ) as file:
        metrics = json.load(file)

    importance = pd.read_csv(
        metrics_path / "feature_importance.csv"
    )

    features = "\n".join(
        f"- {row.Feature}: {row.Importance:.4f}"
        for row in importance.head(5).itertuples()
    )

    df = clean_telco_dataframe(load_raw_data())

    X, y = split_features_target(df)

    X_train, _, y_train, _ = split_dataset(X, y)

    contract_rates = (
        X_train.assign(Churn=y_train)
        .groupby("Contract")["Churn"]
        .mean()
        .sort_values(ascending=False)
    )

    top_contract = contract_rates.index[0]

    report = f"""# Business Insights

## Executive Summary

This project develops a machine learning workflow to
identify telecommunications customers at risk of churn.

The dataset contains {len(df):,} customer records, with
an observed churn prevalence of {df["Churn"].mean():.2%}.

## Model Performance

Selected model: **{metrics["Model"]}**

| Metric | Value |
|---|---:|
| Accuracy | {metrics["accuracy"]:.4f} |
| Precision | {metrics["precision"]:.4f} |
| Recall | {metrics["recall"]:.4f} |
| F1-score | {metrics["f1"]:.4f} |
| ROC-AUC | {metrics["roc_auc"]:.4f} |
| Average Precision | {metrics["average_precision"]:.4f} |
| Decision Threshold | {metrics["threshold"]:.4f} |

## Predictive Features

Top features by held-out permutation importance:

{features}

These are predictive associations, not causal estimates.

## Observed Customer Patterns

Within the training sample, the contract category with
the highest observed churn rate is **{top_contract}**,
with a rate of {contract_rates.iloc[0]:.2%}.

This observation should be investigated further before
drawing causal conclusions.

## Business Recommendations

- Investigate customer satisfaction within higher-risk segments.
- Evaluate retention initiatives through controlled experiments.
- Review onboarding and customer support processes.
- Incorporate business costs into threshold selection.

## Limitations

- Historical sample dataset.
- No external or temporal validation.
- Uncalibrated probability estimates.
- Potential fairness concerns.
- No validated financial impact analysis.

## Conclusion

The project demonstrates the application of statistics,
mathematical modeling and machine learning to a business
classification problem.

Operational deployment requires additional validation.
"""

    destination = (
        PROJECT_ROOT / "reports" / "business_insights.md"
    )

    destination.write_text(
        report,
        encoding="utf-8",
    )

    print(f"Business report generated: {destination}")


if __name__ == "__main__":
    main()