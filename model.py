
import time
import os
import re
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error

from logger import update_predict_log, update_train_log
from cslib import fetch_ts, engineer_features

MODEL_DIR = "models"
MODEL_VERSION = 0.2
MODEL_VERSION_NOTE = "Revenue forecasting model"
DATA_DIR = "cs-train"


def _model_train(df, tag, test=False):

    start = time.time()

    X, y, dates = engineer_features(df)

    if test:
        n = max(1, int(len(X) * 0.3))
        X = X.iloc[:n]
        y = y[:n]
        dates = dates[:n]

    # Chronological train-test split with a 30-day gap
    split = int(len(X) * 0.75)
    train_end = split - 30

    if train_end < 130:
        raise ValueError("Insufficient training data")

    X_train = X.iloc[:train_end]
    X_test = X.iloc[split:]

    y_train = y[:train_end]
    y_test = y[split:]

    # Models for comparison
    models = {
        "Baseline": DummyRegressor(strategy="mean"),

        "Linear Regression": LinearRegression(),

        "Random Forest": GridSearchCV(
            RandomForestRegressor(random_state=42),
            param_grid={
                "n_estimators": [25, 50],
                "max_depth": [5, 10, None]
            },
            cv=TimeSeriesSplit(n_splits=3, gap=30),
            scoring="neg_mean_squared_error",
            n_jobs=1
        )
    }

    scores = {}
    trained_models = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        rmse = float(
            np.sqrt(mean_squared_error(y_test, predictions))
        )

        scores[name] = rmse
        trained_models[name] = model

        print(f"{tag} | {name} | RMSE: {rmse:.2f}")

    # Select best model
    best_name = min(scores, key=scores.get)
    best_model = trained_models[best_name]

    print("Best model:", best_name)

    # Retrain using all available training data
    best_model.fit(X, y)

    folder = "test_models" if test else MODEL_DIR
    os.makedirs(folder, exist_ok=True)

    version = str(MODEL_VERSION).replace(".", "_")
    prefix = "test" if test else "sl"

    model_path = os.path.join(
        folder,
        f"{prefix}-{tag}-{version}.joblib"
    )

    joblib.dump(best_model, model_path)

    # Save model comparison results
    comparison = pd.DataFrame({
        "model": list(scores.keys()),
        "rmse": list(scores.values())
    })

    comparison.to_csv(
        os.path.join(folder, f"{tag}_comparison.csv"),
        index=False
    )

    runtime = time.strftime(
        "%H:%M:%S",
        time.gmtime(time.time() - start)
    )

    update_train_log(
        tag,
        (str(dates[0]), str(dates[-1])),
        scores,
        runtime,
        MODEL_VERSION,
        MODEL_VERSION_NOTE,
        test=test
    )

    return scores


def model_train(data_dir=DATA_DIR, test=False):

    ts_data = fetch_ts(data_dir)

    results = {}

    for country, df in ts_data.items():

        if test and country not in [
            "all", "united_kingdom"
        ]:
            continue

        results[country] = _model_train(
            df, country, test=test
        )

    return results


def model_load(prefix="sl", data_dir=None,
               training=True):

    if data_dir is None:
        data_dir = DATA_DIR

    folder = "test_models" if prefix == "test" else MODEL_DIR

    if not os.path.isdir(folder):
        raise FileNotFoundError("Train the models first")

    files = [
        f for f in os.listdir(folder)
        if f.startswith(prefix + "-")
        and f.endswith(".joblib")
    ]

    if not files:
        raise FileNotFoundError("No saved models found")

    all_models = {}

    for file in files:

        country = file.split("-")[1]

        all_models[country] = joblib.load(
            os.path.join(folder, file)
        )

    ts_data = fetch_ts(data_dir)
    all_data = {}

    for country, df in ts_data.items():

        X, y, dates = engineer_features(
            df, training=training
        )

        all_data[country] = {
            "X": X,
            "y": y,
            "dates": np.array([str(d) for d in dates])
        }

    return all_data, all_models


def model_predict(country, year, month, day,
                  all_models=None, test=False,
                  all_data=None):

    start = time.time()

    country = country.lower().replace(" ", "_")

    if all_models is None or all_data is None:

        prefix = "test" if test else "sl"

        all_data, all_models = model_load(
            prefix=prefix,
            training=False
        )

    if country not in all_models:
        raise ValueError("Country model not found")

    target_date = pd.Timestamp(
        year=int(year),
        month=int(month),
        day=int(day)
    ).strftime("%Y-%m-%d")

    data = all_data[country]
    model = all_models[country]

    if target_date not in data["dates"]:
        raise ValueError("Date outside available data range")

    index = np.where(
        data["dates"] == target_date
    )[0][0]

    query = data["X"].iloc[[index]]

    prediction = float(model.predict(query)[0])

    runtime = time.strftime(
        "%H:%M:%S",
        time.gmtime(time.time() - start)
    )

    update_predict_log(
        country,
        prediction,
        None,
        target_date,
        runtime,
        MODEL_VERSION,
        test=test
    )

    return {
        "country": country,
        "date": target_date,
        "y_pred": prediction,
        "y_proba": None
    }


if __name__ == "__main__":

    print("Training revenue forecasting models...")

    model_train(DATA_DIR, test=False)

    print("Model training completed")
