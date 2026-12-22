
# AI Workflow in Production - Revenue Forecasting

## Project Overview

This project implements a machine learning workflow
for forecasting revenue over the next 30 days using
historical transaction data.

The system is designed to support country-specific
and combined revenue predictions through a REST API.

## Project Objectives

- Automated data ingestion and preprocessing
- Exploratory data analysis and visualization
- Time-series feature engineering
- Machine learning model comparison
- Revenue prediction using Flask API
- Model performance monitoring
- Automated unit testing
- Docker-based deployment

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Flask
- Joblib
- Unittest
- Docker

## Project Structure

| File | Description |
|---|---|
| cslib.py | Data ingestion and feature engineering |
| model.py | Model training and prediction |
| eda.py | Data analysis and visualization |
| app.py | Flask prediction API |
| logger.py | Training and prediction logging |
| monitor.py | Model performance monitoring |
| test_api.py | API unit tests |
| test_model.py | Model unit tests |
| test_logger.py | Logging unit tests |
| run_tests.py | Automated test execution |
| Dockerfile | Container configuration |
| requirements.txt | Project dependencies |

## Machine Learning Models

The project compares three models:

1. Baseline Dummy Regressor
2. Linear Regression
3. Random Forest Regressor

Root Mean Squared Error (RMSE) is used to compare
model performance and select the best model.

## Installation

Install the required dependencies:

    pip install -r requirements.txt

## Model Training

    python model.py

## Exploratory Data Analysis

    python eda.py

## Running the API

    python app.py

The API is available at:

    http://localhost:5000

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| / | GET | API information |
| /health | GET | Health check |
| /predict | POST | Revenue prediction |

Example prediction request:

    {
        "country": "all",
        "date": "2018-01-05"
    }

## Unit Testing

Run all unit tests using:

    python run_tests.py

The test suite covers API functionality,
model prediction, feature engineering,
logging and test-production isolation.

## Model Monitoring

    python monitor.py

The monitoring module compares production RMSE
with reference model performance.

## Docker Deployment

Build the Docker image:

    docker build -t revenue-forecasting .

Run the container:

    docker run -p 5000:5000 revenue-forecasting

## Validation Status

The implementation requires execution and validation
using the supplied training and production datasets.

Model metrics, test results and Docker execution
results must be verified before production use.

## Acknowledgements

Based on the IBM AI Workflow Capstone course
and its provided starter code and datasets.

## Conclusion

This project demonstrates the implementation
of an end-to-end machine learning workflow,
including data processing, model development,
API integration, testing and monitoring.
