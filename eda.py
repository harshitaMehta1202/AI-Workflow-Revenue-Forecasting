
import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path
from cslib import fetch_data

OUTPUT_DIR = "visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def perform_eda(data_dir="cs-train"):

    df = fetch_data(data_dir)

    df["invoice_date"] = pd.to_datetime(
        df["invoice_date"]
    )

    print("Dataset shape:", df.shape)
    print(df.describe())
    print("Missing values:")
    print(df.isnull().sum())

    # 1. Monthly revenue trend
    monthly = df.groupby(
        df["invoice_date"].dt.to_period("M")
    )["price"].sum()

    plt.figure(figsize=(12, 6))
    monthly.plot(marker="o", color="royalblue")
    plt.title("Monthly Revenue Trend")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/monthly_revenue.png")
    plt.close()

    # 2. Top 10 countries by revenue
    countries = df.groupby("country")["price"].sum()
    countries = countries.nlargest(10)

    plt.figure(figsize=(12, 6))
    countries.plot(kind="bar", color="teal")
    plt.title("Top 10 Countries by Revenue")
    plt.xlabel("Country")
    plt.ylabel("Total Revenue")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/country_revenue.png")
    plt.close()

    # 3. Revenue distribution
    plt.figure(figsize=(10, 6))
    plt.hist(df["price"].dropna(), bins=50,
             color="orange", edgecolor="black")
    plt.title("Revenue Distribution")
    plt.xlabel("Transaction Revenue")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/revenue_distribution.png")
    plt.close()

    # 4. Daily revenue trend
    daily = df.groupby("invoice_date")["price"].sum()

    plt.figure(figsize=(12, 6))
    daily.plot(color="purple")
    plt.title("Daily Revenue Trend")
    plt.xlabel("Date")
    plt.ylabel("Revenue")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/daily_revenue.png")
    plt.close()

    print("EDA visualizations saved successfully")


def plot_model_comparison():

    files = list(Path("models").glob("*_comparison.csv"))

    if not files:
        print("Train models before generating comparison")
        return

    for file in files:

        df = pd.read_csv(file)

        country = file.stem.replace("_comparison", "")

        plt.figure(figsize=(8, 5))

        plt.bar(
            df["model"],
            df["rmse"],
            color=["gray", "royalblue", "seagreen"]
        )

        plt.title(f"Model Comparison - {country}")
        plt.xlabel("Model")
        plt.ylabel("RMSE (Lower is Better)")
        plt.tight_layout()

        plt.savefig(
            f"{OUTPUT_DIR}/{country}_comparison.png"
        )

        plt.close()

    print("Model comparison graphs saved")


if __name__ == "__main__":

    perform_eda()
    plot_model_comparison()
