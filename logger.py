import logging
from pathlib import Path


def write_log(message, test=False):
    folder = Path("test_logs" if test else "logs")
    folder.mkdir(exist_ok=True)

    with open(folder / "activity.log", "a") as file:
        file.write(message + "\n")


def update_train_log(country, date_range, metrics,
                     runtime, version, note, test=False):

    message = (
        f"TRAIN | {country} | {date_range} | "
        f"{metrics} | {runtime} | {version} | {note}"
    )

    write_log(message, test)


def update_predict_log(country, prediction, probability,
                       target_date, runtime, version,
                       test=False):

    message = (
        f"PREDICT | {country} | {prediction} | "
        f"{target_date} | {runtime} | {version}"
    )

    write_log(message, test)