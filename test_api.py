
import unittest
from unittest.mock import patch
from app import app


class TestAPI(unittest.TestCase):

    def setUp(self):

        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_home(self):

        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json()["status"], "running"
        )

    def test_health(self):

        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json()["status"], "healthy"
        )

    def test_missing_date(self):

        response = self.client.post(
            "/predict",
            json={"country": "all"}
        )

        self.assertEqual(response.status_code, 400)

    def test_invalid_date(self):

        response = self.client.post(
            "/predict",
            json={
                "country": "all",
                "date": "invalid-date"
            }
        )

        self.assertEqual(response.status_code, 400)

    def test_empty_request(self):

        response = self.client.post("/predict")

        self.assertEqual(response.status_code, 400)

    @patch("app.model_predict")
    def test_valid_prediction(self, mock_predict):

        mock_predict.return_value = {
            "country": "all",
            "date": "2018-01-05",
            "y_pred": 25000.0,
            "y_proba": None
        }

        response = self.client.post(
            "/predict",
            json={
                "country": "all",
                "date": "2018-01-05"
            }
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.get_json()["predicted_revenue"],
            25000.0
        )

        mock_predict.assert_called_once()

    @patch("app.model_predict")
    def test_invalid_country(self, mock_predict):

        mock_predict.side_effect = ValueError(
            "Country model not found"
        )

        response = self.client.post(
            "/predict",
            json={
                "country": "unknown",
                "date": "2018-01-05"
            }
        )

        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":

    unittest.main()
