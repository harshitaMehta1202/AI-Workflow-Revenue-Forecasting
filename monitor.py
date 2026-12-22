
import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from sklearn.metrics import mean_squared_error
from cslib import fetch_ts, engineer_features

MODEL_DIR = "models"
REPORT_DIR = "monitoring"

os.makedirs(REPORT_DIR, exist_ok=True)


def monitor_performance(data_dir="cs-production"):

    production_data = fetch_ts(data_dir)

    reports = []

    model_files = sorted(
        Path(MODEL_DIR).glob("sl-*.joblib")
    )

    for file in model_files:

        country = file.name.split("-")[1]

        if country not in production_data:
            continue

        model = joblib.load(file)

        df = production_data[country]

        if len(df) < 31:
            continue

        X, y, dates = engineer_features(
            df, training=True
        )

        if len(X) == 0:
            continue

        predictions = model.predict(X)

        current_rmse = float(
            np.sqrt(mean_squared_error(y, predictions))
        )

        comparison_file = Path(MODEL_DIR) / (
            f"{country}_comparison.csv"
        )

        reference_rmse = None
        status = "UNKNOWN"

        if comparison_file.exists():

            comparison = pd.read_csv(comparison_file)

            reference_rmse = float(
                comparison["rmse"].min()
            )

            if current_rmse > reference_rmse * 1.20:
                status = "RETRAINING RECOMMENDED"
            else:
                status = "STABLE"

        reports.append({
            "country": country,
            "reference_rmse": reference_rmse,
            "production_rmse": current_rmse,
            "status": status,
            "timestamp": datetime.now().isoformat()
        })

        print(
            f"{country}: "
            f"RMSE={current_rmse:.2f}, "
            f"Status={status}"
        )

    if not reports:
        print("No eligible models or production data")
        return pd.DataFrame()

    report = pd.DataFrame(reports)

    report.to_csv(
        f"{REPORT_DIR}/performance_report.csv",
        index=False
    )

    print("Monitoring report saved successfully")

    return report


if __name__ == "__main__":

    monitor_performance()
