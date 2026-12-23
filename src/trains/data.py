"""Read the challenge file and turn its nested lists into flat tables.

The file holds three R objects. `trainingData` and `testData` are lists with
one entry per journey, and each entry has three small data frames (timings,
congestion and arrival). `historicalCongestion` is a table of long-run
averages by weekday and hour.

Two tables come out of this module. The leg table has one row per leg of a
journey (a journey from Leeds to Sheffield has two to five legs). The
journey table has one row per journey, with the Sheffield state, the
congestion snapshot and, for training journeys, the Nottingham delay.
"""
import numpy as np
import pandas as pd

from . import config

SECONDS_PER_DAY = 24 * 3600


def text_to_seconds(text):
    """Convert 'HH:MM:SS' to seconds after midnight. Missing values stay missing."""
    if text is None or (isinstance(text, float) and np.isnan(text)) or pd.isna(text):
        return np.nan
    hours, minutes, seconds = str(text).split(":")
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds)


def signed_gap(later, earlier):
    """Difference between two clock times in seconds. A gap that crosses midnight is handled.

    A delay or a running time is never close to half a day, so a difference
    beyond twelve hours means the two times fall either side of midnight.
    """
    gap = later - earlier
    return (gap + SECONDS_PER_DAY / 2) % SECONDS_PER_DAY - SECONDS_PER_DAY / 2


def read_rdata(path=None):
    """Return the three R objects as Python objects."""
    import rdata

    path = path or config.RDATA_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. See data/README.md for the file this project expects.")
    converted = rdata.conversion.convert(rdata.parser.parse_file(path))
    return converted["trainingData"], converted["testData"], converted["historicalCongestion"]


def _flatten(journeys, split):
    legs, rows = [], []
    for order, journey in enumerate(journeys):
        timings, congestion, arrival = journey["timings"], journey["congestion"], journey["arrival"]
        journey_id = f"{split}_{order:04d}"
        dep = timings["departure.time"].map(text_to_seconds).to_numpy(dtype=float)
        dep_sched = timings["departure.schedule"].map(text_to_seconds).to_numpy(dtype=float)
        arr = timings["arrival.time"].map(text_to_seconds).to_numpy(dtype=float)
        arr_sched = timings["arrival.schedule"].map(text_to_seconds).to_numpy(dtype=float)
        for leg in range(len(timings)):
            legs.append({
                "journey_id": journey_id, "split": split, "leg": leg, "n_legs": len(timings),
                "from_station": timings["departure.from"].iloc[leg], "to_station": timings["arrival.to"].iloc[leg],
                "dep_sched_s": dep_sched[leg], "dep_s": dep[leg], "arr_sched_s": arr_sched[leg], "arr_s": arr[leg],
                "dep_delay": signed_gap(dep[leg], dep_sched[leg]), "arr_delay": signed_gap(arr[leg], arr_sched[leg]),
                "run_time": signed_gap(arr[leg], dep[leg]), "sched_run_time": signed_gap(arr_sched[leg], dep_sched[leg]),
            })
        nott_sched = text_to_seconds(arrival["arrival.schedule"].iloc[0])
        delay = arrival["delay.secs"].iloc[0]
        row = {
            "journey_id": journey_id, "split": split, "order": order,
            "train_code": timings["train.code"].iloc[0], "day": timings["day.week"].iloc[0], "n_legs": len(timings),
            "route": ">".join([timings["departure.from"].iloc[0]] + timings["arrival.to"].tolist()),
            "leeds_dep_sched_s": dep_sched[0], "shef_arr_sched_s": arr_sched[-1], "shef_arr_s": arr[-1],
            "shef_delay": signed_gap(arr[-1], arr_sched[-1]),
            "nott_sched_s": nott_sched,
            "sched_shef_to_nott": signed_gap(nott_sched, arr_sched[-1]),
            "hour": int(congestion["hour"].iloc[0]), "congestion_day": congestion["week.day"].iloc[0],
            "nott_delay": float(delay) if pd.notna(delay) else np.nan,
        }
        for station in config.STATIONS:
            row[f"{station.lower()}_trains"] = float(congestion[f"{station}.trains"].iloc[0])
            row[f"{station.lower()}_av_delay"] = float(congestion[f"{station}.av.delay"].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(legs)


def load_tables(path=None):
    """Journey table, leg table and historical congestion, with basic checks."""
    training, test, historical = read_rdata(path)
    if len(training) != config.N_TRAIN or len(test) != config.N_TEST:
        raise ValueError(f"expected {config.N_TRAIN} training and {config.N_TEST} test journeys, "
                         f"found {len(training)} and {len(test)}")
    train_journeys, train_legs = _flatten(training, "train")
    test_journeys, test_legs = _flatten(test, "test")
    journeys = pd.concat([train_journeys, test_journeys], ignore_index=True)
    legs = pd.concat([train_legs, test_legs], ignore_index=True)
    journeys["increment"] = journeys["nott_delay"] - journeys["shef_delay"]

    historical = historical.rename(columns={"Day": "day", "Hour": "hour"}).copy()
    historical.columns = [c if c in ("day", "hour") else "hist_" + c.lower().replace(".", "_") for c in historical.columns]
    historical["hour"] = historical["hour"].astype(int)
    for column in historical.columns[2:]:
        historical[column] = historical[column].astype(float)
    return journeys, legs, historical.reset_index(drop=True)
