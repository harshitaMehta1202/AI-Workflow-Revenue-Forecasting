
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from model import model_predict
from cslib import engineer_features


class TestModel(unittest.TestCase):

    def setUp(self):

        self.mock_model = Mock()

        self.mock_model.predict.return_value = np.array(
            [15000.0]
        )

        self.models = {
            "all": self.mock_model
        }

        self.data = {
            "all": {
                "X": pd.DataFrame({
                    "previous_7": [1000],
                    "previous_14": [2000]
                }),
                "y": np.array([15000.0]),
                "dates": np.array(["2018-01-05"])
            }
        }

    @patch("model.update_predict_log")
    def test_prediction(self, mock_log):

        result = model_predict(
            "all", "2018", "01", "05",
            all_models=self.models,
            all_data=self.data,
            test=True
        )

        self.assertEqual(result["y_pred"], 15000.0)
        self.assertIsInstance(result["y_pred"], float)

        mock_log.assert_called_once()

    def test_invalid_country(self):

        with self.assertRaises(ValueError):

            model_predict(
                "unknown", "2018", "01", "05",
                all_models=self.models,
                all_data=self.data,
                test=True
            )

    def test_invalid_date(self):

        with self.assertRaises(ValueError):

            model_predict(
                "all", "2018", "13", "05",
                all_models=self.models,
                all_data=self.data,
                test=True
            )

    def test_date_outside_range(self):

        with self.assertRaises(ValueError):

            model_predict(
                "all", "2026", "01", "05",
                all_models=self.models,
                all_data=self.data,
                test=True
            )

    def test_feature_engineering(self):

        df = pd.DataFrame({
            "date": pd.date_range(
                "2018-01-01", periods=100
            ),
            "revenue": np.full(100, 100.0),
            "unique_invoices": np.full(100, 5),
            "total_views": np.full(100, 20)
        })

        X, y, dates = engineer_features(
            df, training=True
        )

        self.assertGreater(len(X), 0)
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(X), len(dates))

        self.assertFalse(X.isnull().any().any())

        self.assertTrue(np.allclose(y, 3000.0))


if __name__ == "__main__":

    unittest.main()
