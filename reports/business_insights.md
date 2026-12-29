# Business Insights

## Executive Summary

This project develops a machine learning workflow to
identify telecommunications customers at risk of churn.

The dataset contains 7,043 customer records, with
an observed churn prevalence of 26.54%.

## Model Performance

Selected model: **Gradient Boosting**

| Metric | Value |
|---|---:|
| Accuracy | 0.7857 |
| Precision | 0.5870 |
| Recall | 0.6497 |
| F1-score | 0.6168 |
| ROC-AUC | 0.8453 |
| Average Precision | 0.6648 |
| Decision Threshold | 0.4008 |

## Predictive Features

Top features by held-out permutation importance:

- tenure: 0.1030
- Contract: 0.0746
- TotalCharges: 0.0599
- InternetService: 0.0224
- TechSupport: 0.0221

These are predictive associations, not causal estimates.

## Observed Customer Patterns

Within the training sample, the contract category with
the highest observed churn rate is **Month-to-month**,
with a rate of 42.75%.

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
