"""Loader and feature builders on a small hand-made journey list."""
import numpy as np
import pandas as pd
import pytest

from trains import data, features


def journey(code, day, times, hour, delay):
    """Build one journey in the layout the R file gives. `times` is a list of (from, dep, dep sched, to, arr, arr sched)."""
    timings = pd.DataFrame(times, columns=["departure.from", "departure.time", "departure.schedule", "arrival.to", "arrival.time", "arrival.schedule"])
    timings.insert(0, "day.week", day)
    timings.insert(0, "train.code", code)
    congestion = pd.DataFrame([{"week.day": day, "hour": hour, "Leeds.trains": 30, "Leeds.av.delay": 0.5, "Sheffield.trains": 20,
                                "Sheffield.av.delay": 1.0, "Nottingham.trains": 12, "Nottingham.av.delay": 0.0}])
    arrival = pd.DataFrame([{"arrival.to": "NTNG", "arrival.time": None, "arrival.schedule": f"{hour:02d}:58:00", "delay.secs": delay}])
    return {"timings": timings, "congestion": congestion, "arrival": arrival}


@pytest.fixture
def tables():
    a = journey("1Y09", "Tuesday", [("LEEDS", "07:05:30", "07:05:00", "WKFLDKG", "07:22:10", "07:22:00"),
                                    ("WKFLDKG", "07:25:00", "07:24:00", "BNSLY", "07:38:00", "07:36:00"),
                                    ("BNSLY", "07:42:00", "07:40:00", "MEADWHL", "07:54:30", "07:52:00"),
                                    ("MEADWHL", "07:57:00", "07:56:00", "SHEFFLD", "08:03:00", "08:00:00")], 8, -90.0)
    b = journey("1Y13", "Tuesday", [("LEEDS", "08:05:00", "08:05:00", "WKFLDKG", "08:21:00", "08:22:00"),
                                    ("WKFLDKG", "08:24:00", "08:24:00", "SHEFFLD", "08:58:00", "09:00:00")], 9, -200.0)
    journeys, legs = data._flatten([a, b], "train")
    journeys["increment"] = journeys["nott_delay"] - journeys["shef_delay"]
    historical = pd.DataFrame({"day": ["Tuesday"] * 2 + ["Monday"] * 2, "hour": [8, 9, 8, 9],
                               "hist_leeds_trains": [28.0, 29.0, 20.0, 21.0], "hist_leeds_av_delay": [0.4, 0.4, 0.0, 0.0],
                               "hist_sheffield_trains": [18.0, 19.0, 10.0, 11.0], "hist_sheffield_av_delay": [0.5, 0.6, 0.1, 0.2],
                               "hist_nottingham_trains": [11.0, 12.0, 7.0, 8.0], "hist_nottingham_av_delay": [0.1, 0.2, 0.3, 0.4]})
    return journeys, legs, historical


def test_text_to_seconds_matches_the_challenge_sheet_example():
    assert data.text_to_seconds("08:02:42") == 28962
    assert np.isnan(data.text_to_seconds(None))


def test_gap_across_midnight():
    assert data.signed_gap(data.text_to_seconds("00:01:00"), data.text_to_seconds("23:58:00")) == 180
    assert data.signed_gap(data.text_to_seconds("23:58:00"), data.text_to_seconds("00:01:00")) == -180


def test_flat_tables(tables):
    journeys, legs, _ = tables
    assert len(journeys) == 2 and len(legs) == 6
    assert journeys["shef_delay"].tolist() == [180.0, -120.0]          # delay of the last leg, whatever the number of legs
    assert journeys["increment"].tolist() == [-270.0, -80.0]
    assert journeys["sched_shef_to_nott"].tolist() == [3480.0, 3480.0]
    assert journeys["route"].iloc[1] == "LEEDS>WKFLDKG>SHEFFLD"


def test_sheffield_delay_decomposes_into_origin_running_and_dwell(tables):
    journeys, legs, _ = tables
    summary = features.leg_summaries(legs).reindex(journeys["journey_id"])
    rebuilt = (summary["origin_dep_delay"] + summary["run_excess_total"] + summary["dwell_excess_total"]).to_numpy()
    assert rebuilt == pytest.approx(journeys["shef_delay"].to_numpy())


def test_week5_features_follow_the_r_formulas(tables):
    journeys, legs, historical = tables
    f = features.week5_features(journeys, legs, historical).set_index("journey_id")
    first = f.loc["train_0000"]
    leg_delays = np.array([10.0, 120.0, 150.0, 180.0])
    assert first["mean_delay"] == pytest.approx(leg_delays.mean())
    assert first["sd_delay"] == pytest.approx(leg_delays.std(ddof=1))
    assert first["shef_delay_ratio"] == pytest.approx(180 / (leg_delays.mean() + 10))
    assert first["delay_trend"] == 170 and first["delay_momentum"] == 30
    assert first["delay_acceleration"] == pytest.approx(180 - 2 * 150 + 120)
    assert first["hour_cos"] == pytest.approx(np.cos(2 * np.pi * 8 / 24))
    assert first["shef_trains_dev"] == pytest.approx(20 - (18 + 10) / 2)       # history averaged over weekdays, as in the R code
    assert first["nott_delay_dev"] == pytest.approx(-(0.1 + 0.3) / 2)          # no current value in it, as in the R code
    assert first["network_trains_dev"] == first["shef_trains_dev"]
    second = f.loc["train_0001"]
    assert second["delay_acceleration"] == 0 and second["delay_momentum"] == pytest.approx(-120 - (-60))
    assert second["lag1_shef_delay"] == 180 and first["lag1_shef_delay"] == 0
    assert second["delay_growth"] == -300


def test_rebuilt_features_match_history_on_weekday_and_hour(tables):
    journeys, legs, historical = tables
    f = features.journey_features(journeys, legs, historical).set_index("journey_id")
    assert f.loc["train_0000", "sheffield_trains_dev"] == pytest.approx(20 - 18)
    assert f.loc["train_0001", "nottingham_av_delay_dev"] == pytest.approx(0.0 - 0.2)
    assert f.loc["train_0000", "standard_route"] == 1 and f.loc["train_0001", "standard_route"] == 0
    assert f.loc["train_0001", "delay_2_before"] == f.loc["train_0001", "origin_dep_delay"]      # short route falls back to the origin
    assert not f.isna().any().any()


def test_target_mean_encoder_shrinks_small_groups_and_handles_unseen_keys():
    frame = pd.DataFrame({"hour": [7, 7, 7, 8]})
    encoder = features.TargetMeanEncoder(["hour"], smoothing=1.0).fit(frame, [10.0, 10.0, 10.0, 50.0])
    overall = 20.0
    assert encoder.transform(pd.DataFrame({"hour": [7]}))[0] == pytest.approx((30 + overall) / 4)
    assert encoder.transform(pd.DataFrame({"hour": [8]}))[0] == pytest.approx((50 + overall) / 2)
    assert encoder.transform(pd.DataFrame({"hour": [9]}))[0] == pytest.approx(overall)
