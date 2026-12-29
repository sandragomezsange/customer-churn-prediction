# Technical Interview Preparation

## 60-Second Project Presentation

I developed an end-to-end customer churn prediction
portfolio project using Python and Scikit-learn.

The project includes data cleaning, exploratory data
analysis, preprocessing pipelines, model comparison,
hyperparameter optimization and held-out evaluation.

I compared Logistic Regression, Decision Tree,
Random Forest and Gradient Boosting.

The final model was selected using cross-validation
and Average Precision, with an independent validation
subset for threshold optimization.

The project also includes model interpretability,
automated tests and a reproducible prediction interface.

## Technical Interview Questions

### 1. What is customer churn?

Customer churn occurs when a customer stops using a
company's products or services.

### 2. What type of problem is this?

A supervised binary classification problem.

### 3. Why is the dataset imbalanced?

Approximately 26.54% of customers in the original sample
belong to the positive churn class.

### 4. Why is accuracy insufficient?

A model predicting the majority class can obtain a
relatively high accuracy while failing to identify churn.

### 5. What is precision?

The proportion of predicted churn cases that are
actual churn cases.

### 6. What is recall?

The proportion of actual churn cases correctly identified.

### 7. What is the F1-score?

The harmonic mean of precision and recall.

### 8. What is ROC-AUC?

A measure of a classifier's ability to rank positive
observations above negative observations.

### 9. What is Average Precision?

A summary of precision-recall performance across
classification thresholds.

### 10. Why use cross-validation?

To estimate performance across multiple data subsets
and support model and hyperparameter selection.

### 11. What is data leakage?

The use of information during training or model selection
that would not legitimately be available at prediction time.

### 12. Why use preprocessing pipelines?

To ensure that fitted transformations are applied
consistently and learned only from training data.

### 13. Why use stratified splitting?

To preserve approximately the same target class
proportions across data subsets.

### 14. What is permutation importance?

A measure of the decrease in predictive performance
when a feature is randomly shuffled.

### 15. What is threshold optimization?

Selecting the probability cutoff used to convert model
scores into class predictions. It should be performed
without using the final test set.

## Future Work

- Probability calibration.
- External validation.
- Cost-sensitive learning.
- Model fairness assessment.
- Explainable AI.
- Business impact experimentation.

## Personal Review

Before an interview, inspect the actual metrics,
explain the selected model, and reproduce the workflow
without relying exclusively on this preparation guide.