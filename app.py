

from flask import Flask, request, jsonify
from model import model_predict
from datetime import datetime

app = Flask(__name__)


@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "message": "Revenue Forecasting API",
        "status": "running",
        "version": "1.0"
    })


@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy"
    }), 200


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "JSON request body required"
        }), 400

    country = data.get("country", "all")
    date = data.get("date")

    if not isinstance(country, str):
        return jsonify({
            "error": "Country must be a string"
        }), 400

    if not date:
        return jsonify({
            "error": "Date is required"
        }), 400

    try:

        target = datetime.strptime(date, "%Y-%m-%d")

        result = model_predict(
            country=country,
            year=str(target.year),
            month=str(target.month),
            day=str(target.day)
        )

        return jsonify({
            "country": result["country"],
            "date": result["date"],
            "predicted_revenue": result["y_pred"],
            "forecast_period": "30 days"
        }), 200

    except (ValueError, TypeError) as error:

        return jsonify({
            "error": str(error)
        }), 400

    except FileNotFoundError:

        return jsonify({
            "error": "Trained models are not available"
        }), 503

    except Exception:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Internal server error"
        }), 500


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
