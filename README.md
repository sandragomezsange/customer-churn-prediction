# Customer Churn Prediction

### End-to-End Machine Learning for Customer Retention

A reproducible machine learning project focused on predicting
customer attrition using mathematical modeling, statistical
analysis and supervised classification techniques.

Developed as a Mathematical Engineering portfolio project.

---

## Project Overview

Customer churn prediction is an important application of
machine learning in business analytics.

This project investigates customer characteristics associated
with churn and compares four classification algorithms to
identify customers at risk of leaving a telecommunications
company.

## Project Objectives

- Perform data quality assessment and exploratory analysis.
- Develop reusable preprocessing pipelines.
- Compare supervised machine learning algorithms.
- Optimize model hyperparameters through cross-validation.
- Address class imbalance through appropriate evaluation metrics.
- Evaluate the selected model on unseen data.
- Interpret predictive features.
- Provide a reproducible customer prediction interface.

## Dataset

**IBM Telco Customer Churn**

| Attribute | Value |
|---|---:|
| Observations | 7,043 |
| Original columns | 21 |
| Churned customers | 1,869 |
| Retained customers | 5,174 |
| Churn prevalence | 26.54% |

Source:

https://github.com/IBM-Labs/telco-customer-churn-on-icp4d

The raw dataset is excluded from this repository.
Refer to the original source for its usage conditions.

## Technology Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook
- Joblib
- Pytest

## Methodology

1. Data loading and schema validation.
2. Data quality assessment.
3. Data cleaning.
4. Stratified data splitting.
5. Exploratory data analysis.
6. Numerical and categorical preprocessing.
7. Model training and hyperparameter optimization.
8. Validation-based threshold selection.
9. Held-out model evaluation.
10. Permutation feature importance.
11. Customer inference.

### Preprocessing

Numerical features are imputed using the median and
standardized. Categorical features are imputed and encoded
using One-Hot Encoding.

All fitted preprocessing operations are encapsulated within
Scikit-learn pipelines.

## Machine Learning Models

| Model | Description |
|---|---|
| Logistic Regression | Linear probabilistic classifier |
| Decision Tree | Rule-based nonlinear classifier |
| Random Forest | Ensemble of decision trees |
| Gradient Boosting | Sequential boosting ensemble |

Model selection uses stratified five-fold cross-validation
and Average Precision.

An independent validation subset is used to select the
classification threshold. The test set remains independent
of both selection processes.

## Exploratory Data Analysis

### Customer Churn Distribution

![Churn Distribution](results/figures/churn_distribution.png)

### Churn by Contract Type

![Contract Analysis](results/figures/churn_by_contract.png)

### Numerical Feature Correlations

![Correlation Matrix](results/figures/correlation_matrix.png)

## Model Performance

### Model Comparison

![Model Comparison](results/figures/model_comparison.png)

### Confusion Matrix

![Confusion Matrix](results/figures/confusion_matrix.png)

### ROC Curve

![ROC Curve](results/figures/roc_curve.png)

### Precision-Recall Curve

![Precision Recall Curve](results/figures/precision_recall_curve.png)

### Feature Importance

![Feature Importance](results/figures/feature_importance.png)

The complete numerical results are available in:

- [Cross-validation results](results/metrics/cv_comparison.csv)
- [Model comparison](results/metrics/model_comparison.csv)
- [Selected model evaluation](results/metrics/selected_model_evaluation.csv)
- [Final metrics](results/metrics/final_metrics.json)
- [Feature importance](results/metrics/feature_importance.csv)

## Repository Structure

```text
customer-churn-prediction/
├── data/
├── notebooks/
├── src/
├── models/
├── results/
│   ├── figures/
│   └── metrics/
├── tests/
├── reports/
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

Python 3.12 is the development environment.

```bash
python -m venv .venv
```

Activate the virtual environment appropriate for your
operating system, or use its Python executable directly.

```bash
python -m pip install -r requirements.txt
```

Download the IBM Telco Customer Churn dataset from
the source repository and place it at:

```text
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

The file originally named Telco-Customer-Churn.csv
should be renamed as indicated above.

## Running the Project

From the repository root:

```bash
python -m src.data_loader
python -m src.preprocessing
python -m src.exploratory_analysis
python -m src.train
python -m src.evaluate
```

### Example Prediction

```bash
python -m src.predict --input-file data/example_customer.json
```

### Automated Tests

```bash
python -m pytest -v
```

### Jupyter Notebook

[Open the complete analysis notebook](notebooks/customer_churn_analysis.ipynb)

Generate the model and results before executing the notebook.

## Business Implications

Predictive churn models can help identify customer
segments that deserve further investigation and support
prioritization of retention initiatives.

Predictive associations do not demonstrate causal effects,
and business impact requires independent validation.

## Limitations

- Historical sample dataset.
- No external or temporal validation.
- Uncalibrated probability estimates.
- Potential demographic fairness concerns.
- No validated financial impact assessment.

## Future Improvements

- Probability calibration.
- Explainable AI techniques.
- Fairness evaluation.
- Temporal validation.
- Cost-sensitive threshold optimization.
- Interactive prediction dashboard.

## Author

**[SANDRA GOMEZ SANGE]**

Mathematical Engineering Student  
Universidad CEU San Pablo — Madrid, Spain

Interests: Data Science, Artificial Intelligence,
Machine Learning and Applied Mathematics.

Development assisted by AI tools.