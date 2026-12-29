"""
Customer Churn Prediction
Module: Exploratory Data Analysis
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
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


FIGURES_PATH = PROJECT_ROOT / "results" / "figures"

sns.set_theme(
    style="whitegrid",
    palette=["#2563EB", "#EF4444"],
)

plt.rcParams["figure.dpi"] = 150


def save_figure(filename):
    """Save and close the current figure."""

    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(
        FIGURES_PATH / filename,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    print(f"Generated: {filename}")


def plot_churn_distribution(df):

    plt.figure(figsize=(7, 5))

    ax = sns.countplot(
        data=df,
        x="Churn",
        order=[0, 1],
        color="#2563EB",
    )

    ax.set_xticks([0, 1], ["Retained", "Churned"])
    ax.bar_label(ax.containers[0])

    plt.title("Customer Churn Distribution")
    plt.xlabel("Customer status")
    plt.ylabel("Number of customers")

    save_figure("churn_distribution.png")


def plot_churn_rate_by_category(df, column, filename):

    rates = (
        df.groupby(column)["Churn"]
        .mean()
        .mul(100)
        .sort_values()
    )

    plt.figure(figsize=(10, 5))

    ax = rates.plot(
        kind="barh",
        color="#2563EB",
    )

    ax.bar_label(
        ax.containers[0],
        fmt="%.1f%%",
        padding=4,
    )

    plt.xlim(0, 105)
    plt.title(f"Churn Rate by {column}")
    plt.xlabel("Churn rate (%)")
    plt.ylabel(column)

    save_figure(filename)


def plot_churn_by_tenure(df):

    plot_df = df.assign(
        Status=df["Churn"].map(
            {0: "Retained", 1: "Churned"}
        )
    )

    plt.figure(figsize=(10, 5))

    sns.histplot(
        data=plot_df,
        x="tenure",
        hue="Status",
        bins=24,
        multiple="layer",
        alpha=0.6,
    )

    plt.title("Customer Tenure by Churn Status")
    plt.xlabel("Tenure (months)")
    plt.ylabel("Number of customers")

    save_figure("churn_by_tenure.png")


def plot_monthly_charges(df):

    plot_df = df.assign(
        Status=df["Churn"].map(
            {0: "Retained", 1: "Churned"}
        )
    )

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=plot_df,
        x="Status",
        y="MonthlyCharges",
        color="#60A5FA",
    )

    plt.title("Monthly Charges by Churn Status")
    plt.xlabel("Customer status")
    plt.ylabel("Monthly charges")

    save_figure("churn_by_monthly_charges.png")


def plot_correlation_matrix(df):

    correlation = df.select_dtypes(
        include="number"
    ).corr()

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
    )

    plt.title("Numerical Feature Correlations")

    save_figure("correlation_matrix.png")


def plot_churn_by_services(df):

    services = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]

    records = []

    for service in services:

        selected = df[df[service] == "Yes"]

        records.append({
            "Service": service,
            "ChurnRate": selected["Churn"].mean() * 100,
        })

    service_df = pd.DataFrame(records)

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=service_df,
        x="ChurnRate",
        y="Service",
        color="#2563EB",
    )

    plt.title("Churn Rate Among Service Subscribers")
    plt.xlabel("Churn rate (%)")
    plt.ylabel("Service")
    plt.xlim(0, 100)

    save_figure("churn_by_services.png")


def generate_eda_figures(df):

    plot_churn_distribution(df)

    plot_churn_rate_by_category(
        df,
        "Contract",
        "churn_by_contract.png",
    )

    plot_churn_rate_by_category(
        df,
        "PaymentMethod",
        "churn_by_payment_method.png",
    )

    plot_churn_by_tenure(df)
    plot_monthly_charges(df)
    plot_correlation_matrix(df)
    plot_churn_by_services(df)


def main():

    df = clean_telco_dataframe(load_raw_data())

    X, y = split_features_target(df)

    X_train, _, y_train, _ = split_dataset(X, y)

    # EDA is restricted to training data.
    train_df = X_train.copy()
    train_df["Churn"] = y_train

    generate_eda_figures(train_df)

    print("\nEDA completed successfully.")


if __name__ == "__main__":
    main()
    