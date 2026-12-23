"""Feature tables.

Two feature sets are built from the same flat tables.

`week5_features` reproduces the feature set of the group's final R model
(Week 5), including two details that I regard as errors, so that the R
result can be re-created and each error can be measured.

`journey_features` is the feature set of this rebuild. It uses only what is
known when the train reaches Sheffield, and it contains nothing computed
from the target. Target-based features are added inside each training fold
by `TargetMeanEncoder`.
"""
import numpy as np
import pandas as pd

from . import config

STANDARD_ROUTE = "LEEDS>WKFLDKG>BNSLY>MEADWHL>SHEFFLD"


# ---------------------------------------------------------------------------
# Leg-level summaries shared by both feature sets
# ---------------------------------------------------------------------------
def leg_summaries(legs):
    """One row per journey with summaries of the leg-level delays."""
    ordered = legs.sort_values(["journey_id", "leg"])
    grouped = ordered.groupby("journey_id", sort=False)

    def nth_from_end(column, k):
        return grouped[column].apply(lambda s: s.iloc[-k] if len(s) >= k else np.nan)

    out = pd.DataFrame({
        "mean_delay": grouped["arr_delay"].mean(),
        "max_delay": grouped["arr_delay"].max(),
        "min_delay": grouped["arr_delay"].min(),
        "sd_delay": grouped["arr_delay"].std(ddof=1).fillna(0.0),
        "mean_leg_time": grouped["run_time"].mean(),
        "first_leg_delay": grouped["arr_delay"].first(),
        "origin_dep_delay": grouped["dep_delay"].first(),
        "delay_1_before": nth_from_end("arr_delay", 2),
        "delay_2_before": nth_from_end("arr_delay", 3),
        "last_leg_run_excess": grouped.apply(lambda g: g["run_time"].iloc[-1] - g["sched_run_time"].iloc[-1], include_groups=False),
        "run_excess_total": grouped.apply(lambda g: (g["run_time"] - g["sched_run_time"]).sum(), include_groups=False),
    })
    # Time spent standing at intermediate stations beyond the timetable.
    ordered = ordered.assign(next_dep=grouped["dep_s"].shift(-1), next_dep_sched=grouped["dep_sched_s"].shift(-1))
    dwell_excess = (ordered["next_dep"] - ordered["arr_s"]) - (ordered["next_dep_sched"] - ordered["arr_sched_s"])
    out["dwell_excess_total"] = dwell_excess.groupby(ordered["journey_id"], sort=False).sum(min_count=1).fillna(0.0)
    out["last_dwell_excess"] = dwell_excess.groupby(ordered["journey_id"], sort=False).apply(
        lambda s: s.dropna().iloc[-1] if s.notna().any() else 0.0)
    return out


# ---------------------------------------------------------------------------
# Feature set of the group's R model (Week 5)
# ---------------------------------------------------------------------------
WEEK5_GROUPS = {
    "journey summaries": ["shef_delay", "mean_delay", "max_delay", "min_delay", "sd_delay", "mean_leg_time", "shef_delay_ratio"],
    "delay dynamics": ["delay_trend", "delay_momentum", "delay_acceleration", "delay_last_vs_mean"],
    "congestion": ["shef_trains", "nott_trains", "shef_av_delay"],
    "time": ["hour", "hour_cos"],
    "historical deviation": ["shef_trains_dev", "shef_delay_dev", "nott_trains_dev", "nott_delay_dev",
                             "network_trains_dev", "network_delay_dev"],
    "row order": ["lag1_shef_delay", "rolling_mean_shef_3", "delay_growth", "delay_ratio_prev"],
}
WEEK5_TARGET_FEATURE = "hour_mean_increment"      # computed from the target, added separately


def week5_features(journeys, legs, historical):
    """The 26 target-free features of the R model, computed as the R code computes them.

    Two details are kept on purpose and flagged in the report. The
    historical table is matched on hour alone and averaged over the seven
    weekdays, and `nott_delay_dev` is the negative of the historical value
    with no current value in it. The row-order features use the order of the
    list each journey came from.
    """
    summary = leg_summaries(legs).reindex(journeys["journey_id"]).reset_index(drop=True)
    j = journeys.reset_index(drop=True)
    out = pd.DataFrame({"journey_id": j["journey_id"], "split": j["split"]})
    shef = j["shef_delay"]
    out["shef_delay"] = shef
    for column in ("mean_delay", "max_delay", "min_delay", "sd_delay", "mean_leg_time"):
        out[column] = summary[column]
    out["shef_delay_ratio"] = shef / (summary["mean_delay"].abs() + 10)
    out["delay_trend"] = shef - summary["first_leg_delay"]
    out["delay_momentum"] = (shef - summary["delay_1_before"]).fillna(0.0)
    out["delay_acceleration"] = (shef - 2 * summary["delay_1_before"] + summary["delay_2_before"]).fillna(0.0)
    out["delay_last_vs_mean"] = shef - summary["mean_delay"]
    out["shef_trains"], out["nott_trains"], out["shef_av_delay"] = j["sheffield_trains"], j["nottingham_trains"], j["sheffield_av_delay"]
    out["hour"] = j["hour"].astype(float)
    out["hour_cos"] = np.cos(2 * np.pi * j["hour"] / 24)

    by_hour = historical.groupby("hour")[["hist_sheffield_trains", "hist_nottingham_trains",
                                          "hist_sheffield_av_delay", "hist_nottingham_av_delay"]].mean()
    hist = by_hour.reindex(j["hour"]).reset_index(drop=True)
    out["shef_trains_dev"] = j["sheffield_trains"] - hist["hist_sheffield_trains"]
    out["shef_delay_dev"] = j["sheffield_av_delay"] - hist["hist_sheffield_av_delay"]
    out["nott_trains_dev"] = j["nottingham_trains"] - hist["hist_nottingham_trains"]
    out["nott_delay_dev"] = -hist["hist_nottingham_av_delay"]
    out["network_trains_dev"] = out["shef_trains_dev"]
    out["network_delay_dev"] = out["shef_delay_dev"] + out["nott_delay_dev"]

    for split, part in out.groupby("split", sort=False):
        ordered = part["shef_delay"]
        lag = ordered.shift(1).fillna(0.0)
        rolling = ordered.rolling(3).mean().fillna(ordered)
        out.loc[part.index, "lag1_shef_delay"] = lag
        out.loc[part.index, "rolling_mean_shef_3"] = rolling
        out.loc[part.index, "delay_growth"] = ordered - lag
        out.loc[part.index, "delay_ratio_prev"] = ordered / (lag.abs() + 30)
    return out


# ---------------------------------------------------------------------------
# Feature set of this rebuild
# ---------------------------------------------------------------------------
FEATURE_GROUPS = {
    "sheffield state": ["shef_delay"],
    "delay history": ["origin_dep_delay", "delay_1_before", "delay_2_before", "max_delay", "min_delay", "mean_delay",
                      "sd_delay", "last_leg_run_excess", "run_excess_total", "dwell_excess_total", "last_dwell_excess"],
    "route": ["n_legs", "standard_route", "via_normanton"],
    "time": ["hour", "day_index", "is_weekend"],
    "congestion": ["leeds_trains", "leeds_av_delay", "sheffield_trains", "sheffield_av_delay",
                   "nottingham_trains", "nottingham_av_delay"],
    "historical deviation": ["leeds_trains_dev", "leeds_av_delay_dev", "sheffield_trains_dev", "sheffield_av_delay_dev",
                             "nottingham_trains_dev", "nottingham_av_delay_dev"],
}


def journey_features(journeys, legs, historical):
    """Target-free features for every journey in the training and test lists."""
    summary = leg_summaries(legs).reindex(journeys["journey_id"]).reset_index(drop=True)
    j = journeys.reset_index(drop=True)
    out = pd.DataFrame({"journey_id": j["journey_id"], "split": j["split"], "shef_delay": j["shef_delay"]})
    for column in FEATURE_GROUPS["delay history"]:
        out[column] = summary[column]
    # Short routes have no second or third stop before Sheffield. The delay at the origin stands in.
    out["delay_1_before"] = out["delay_1_before"].fillna(out["origin_dep_delay"])
    out["delay_2_before"] = out["delay_2_before"].fillna(out["origin_dep_delay"])
    out["n_legs"] = j["n_legs"].astype(float)
    out["standard_route"] = (j["route"] == STANDARD_ROUTE).astype(float)
    out["via_normanton"] = j["route"].str.contains("NORMNTN").astype(float)
    out["hour"] = j["hour"].astype(float)
    out["day_index"] = j["day"].map({day: i for i, day in enumerate(config.DAY_ORDER)}).astype(float)
    out["is_weekend"] = (out["day_index"] >= 5).astype(float)
    matched = j[["day", "hour"]].merge(historical, on=["day", "hour"], how="left", validate="many_to_one")
    if matched.iloc[:, 2:].isna().any().any():
        raise ValueError("a journey has no historical row for its weekday and hour")
    for station in ("leeds", "sheffield", "nottingham"):
        for measure in ("trains", "av_delay"):
            out[f"{station}_{measure}"] = j[f"{station}_{measure}"]
            out[f"{station}_{measure}_dev"] = j[f"{station}_{measure}"] - matched[f"hist_{station}_{measure}"]
    return out


class TargetMeanEncoder:
    """Mean of the target by category, learned on training rows only.

    Small categories are pulled towards the overall mean. With n rows in a
    category the encoded value is (n * category mean + m * overall mean) / (n + m).
    A category that was not seen in training gets the overall mean.
    """

    def __init__(self, columns, smoothing=10.0):
        self.columns = list(columns)
        self.smoothing = smoothing

    def fit(self, frame, target):
        self.overall_ = float(np.mean(target))
        stats = frame[self.columns].assign(_y=np.asarray(target)).groupby(self.columns)["_y"].agg(["sum", "size"])
        self.table_ = (stats["sum"] + self.smoothing * self.overall_) / (stats["size"] + self.smoothing)
        return self

    def transform(self, frame):
        keys = pd.MultiIndex.from_frame(frame[self.columns]) if len(self.columns) > 1 else frame[self.columns[0]]
        return self.table_.reindex(keys).fillna(self.overall_).to_numpy()
