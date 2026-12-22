
import unittest
import os
import tempfile
from pathlib import Path

from logger import (
    write_log,
    update_train_log,
    update_predict_log
)


class TestLogger(unittest.TestCase):

    def setUp(self):

        self.original_dir = os.getcwd()
        self.temp_dir = tempfile.TemporaryDirectory()

        os.chdir(self.temp_dir.name)

    def tearDown(self):

        os.chdir(self.original_dir)
        self.temp_dir.cleanup()

    def test_log_creation(self):

        write_log("Test log message", test=True)

        path = Path("test_logs/activity.log")

        self.assertTrue(path.exists())

        content = path.read_text()

        self.assertIn("Test log message", content)

    def test_training_log(self):

        update_train_log(
            "all",
            ("2018-01-01", "2018-12-31"),
            {"rmse": 100.0},
            "00:00:01",
            0.2,
            "Test training",
            test=True
        )

        content = Path(
            "test_logs/activity.log"
        ).read_text()

        self.assertIn("TRAIN", content)
        self.assertIn("all", content)
        self.assertIn("rmse", content)

    def test_prediction_log(self):

        update_predict_log(
            "all",
            15000.0,
            None,
            "2018-01-05",
            "00:00:01",
            0.2,
            test=True
        )

        content = Path(
            "test_logs/activity.log"
        ).read_text()

        self.assertIn("PREDICT", content)
        self.assertIn("15000.0", content)

    def test_log_isolation(self):

        write_log("Production log", test=False)
        write_log("Testing log", test=True)

        production = Path(
            "logs/activity.log"
        ).read_text()

        testing = Path(
            "test_logs/activity.log"
        ).read_text()

        self.assertIn("Production log", production)
        self.assertIn("Testing log", testing)

        self.assertNotIn("Testing log", production)
        self.assertNotIn("Production log", testing)


if __name__ == "__main__":

    unittest.main()
