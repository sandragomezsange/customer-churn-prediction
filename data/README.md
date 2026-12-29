# Dataset Documentation

## Source

IBM Telco Customer Churn sample dataset.

https://github.com/IBM-Labs/telco-customer-churn-on-icp4d

## Dataset Characteristics

- 7,043 customer records.
- 21 original variables.
- Binary target: Churn.
- Numerical and categorical features.
- Historical sample data.

## Data Preparation

The original CSV must be placed at:

data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv

The raw dataset is not redistributed within this repository.

## Data Quality

TotalCharges contains entries requiring numerical conversion.

Customer identifiers are excluded from predictive modeling.

Missing numerical values are handled within the training pipeline.

## Example Customer

example_customer.json contains a fictional customer record
for testing the prediction interface.