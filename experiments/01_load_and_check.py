"""Stage 1. Read the challenge file, check it and save flat tables.

Outputs
    data/processed/journeys.parquet, legs.parquet, historical.parquet,
    features_week5.parquet, features_rebuilt.parquet
    results/raw/01_*.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trains import config, data, features  # noqa: E402
from trains.reporting import Summary, ensure_folders, save_table, sha256  # noqa: E402

N_PERMUTATIONS = 2000


def lag1_correlation(values):
    values = np.asarray(values, dtype=float)
    return float(np.corrcoef(values[:-1], values[1:])[0, 1])


def order_test(values, rng):
    """Lag-1 correlation in list order, and how often a random order gives one at least as large."""
    observed = lag1_correlation(values)
    shuffled = np.array([lag1_correlation(rng.permutation(values)) for _ in range(N_PERMUTATIONS)])
    return observed, float((np.abs(shuffled) >= abs(observed)).mean())


def main():
    ensure_folders()
    summary = Summary("STAGE 1. LOAD AND CHECK")
    rng = np.random.default_rng(config.RANDOM_STATE)
    journeys, legs, historical = data.load_tables()
    train, test = journeys[journeys["split"] == "train"], journeys[journeys["split"] == "test"]

    inventory = pd.DataFrame([{"file": config.RDATA_FILE.name, "bytes": config.RDATA_FILE.stat().st_size,
                               "sha256": sha256(config.RDATA_FILE), "training_journeys": len(train), "test_journeys": len(test),
                               "legs": len(legs), "historical_rows": len(historical)}])
    save_table(inventory, "01_file_inventory")
    summary.add("File", inventory.drop(columns="sha256").T)

    # --- Structure ----------------------------------------------------------
    structure = pd.DataFrame({
        "training": train["n_legs"].value_counts().sort_index(), "test": test["n_legs"].value_counts().sort_index()}).fillna(0).astype(int)
    structure.index.name = "legs_in_journey"
    routes = journeys.groupby(["route", "split"]).size().unstack(fill_value=0).sort_values("train", ascending=False)
    save_table(structure, "01_legs_per_journey", index=True)
    save_table(routes, "01_routes", index=True)
    summary.add("Legs per journey", structure)
    summary.add("Route variants", routes)

    summaries = features.leg_summaries(legs).reindex(journeys["journey_id"])
    identity = journeys["shef_delay"].to_numpy() - (summaries["origin_dep_delay"] + summaries["run_excess_total"] + summaries["dwell_excess_total"]).to_numpy()
    checks = pd.DataFrame([
        {"check": "missing values in the leg table", "value": int(legs.isna().sum().sum())},
        {"check": "training journeys without a Nottingham delay", "value": int(train["nott_delay"].isna().sum())},
        {"check": "test journeys with a Nottingham delay (labels are hidden)", "value": int(test["nott_delay"].notna().sum())},
        {"check": "journeys whose congestion weekday differs from the timetable weekday", "value": int((journeys["day"] != journeys["congestion_day"]).sum())},
        {"check": "journeys whose congestion hour differs from the scheduled Sheffield arrival hour",
         "value": int((journeys["hour"] != journeys["shef_arr_sched_s"] // 3600).sum())},
        {"check": "distinct scheduled times from Sheffield to Nottingham (minutes)", "value": journeys["sched_shef_to_nott"].div(60).nunique()},
        {"check": "scheduled time from Sheffield to Nottingham (minutes)", "value": journeys["sched_shef_to_nott"].iloc[0] / 60},
        {"check": "journeys with a missing weekday and hour in the historical table",
         "value": int(journeys[["day", "hour"]].merge(historical, on=["day", "hour"], how="left")["hist_leeds_trains"].isna().sum())},
        {"check": "largest error in: Sheffield delay = origin delay + running excess + dwell excess (seconds)", "value": float(np.abs(identity).max())},
        {"check": "legs whose running time is negative or above two hours", "value": int(((legs["run_time"] <= 0) | (legs["run_time"] > 7200)).sum())},
    ])
    save_table(checks, "01_data_checks")
    summary.add("Data checks", checks)

    # --- Target -------------------------------------------------------------
    target = train[["shef_delay", "nott_delay", "increment"]].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    target["skewness"] = train[["shef_delay", "nott_delay", "increment"]].skew()
    save_table(target, "01_target_summary", index=True)
    summary.add("Delays in the training journeys (seconds). Increment = Nottingham delay minus Sheffield delay", target)
    correlations = pd.DataFrame([{
        "corr(Nottingham delay, Sheffield delay)": train["nott_delay"].corr(train["shef_delay"]),
        "corr(increment, Sheffield delay)": train["increment"].corr(train["shef_delay"]),
        "share of trains early at Nottingham": (train["nott_delay"] < 0).mean(),
        "share of trains late at Sheffield": (train["shef_delay"] > 0).mean(),
        "share above ten minutes late at Nottingham": (train["nott_delay"] > config.SEVERE_DELAY_SECONDS).mean()}])
    save_table(correlations, "01_target_relations")
    summary.add("Relations", correlations.T)

    # --- Is the list order a time order? ------------------------------------
    rows = []
    for name, part in (("training", train), ("test", test)):
        day_index = part["day"].map({d: i for i, d in enumerate(config.DAY_ORDER)}).to_numpy()
        depart = part["leeds_dep_sched_s"].to_numpy()
        same_day = np.diff(day_index) == 0
        delay_corr, delay_p = order_test(part["shef_delay"], rng)
        hour_corr, hour_p = order_test(part["hour"], rng)
        rows.append({
            "list": name, "journeys": len(part),
            "neighbours on the same weekday": float(same_day.mean()),
            "of those, later train listed after earlier train": float((np.diff(depart)[same_day] > 0).mean()),
            "weekday steps of exactly one day": float(((np.diff(day_index) % 7) == 1).sum() / max(1, (~same_day).sum())),
            "lag-1 correlation of hour": hour_corr, "permutation p (hour)": hour_p,
            "lag-1 correlation of Sheffield delay": delay_corr, "permutation p (Sheffield delay)": delay_p})
    order = pd.DataFrame(rows)
    save_table(order, "01_list_order_test")
    summary.add("Test of whether each list is in time order", order.set_index("list").T)

    # --- Save tables --------------------------------------------------------
    journeys.to_parquet(config.DATA_PROCESSED / "journeys.parquet", index=False)
    legs.to_parquet(config.DATA_PROCESSED / "legs.parquet", index=False)
    historical.to_parquet(config.DATA_PROCESSED / "historical.parquet", index=False)
    features.week5_features(journeys, legs, historical).to_parquet(config.DATA_PROCESSED / "features_week5.parquet", index=False)
    features.journey_features(journeys, legs, historical).to_parquet(config.DATA_PROCESSED / "features_rebuilt.parquet", index=False)
    summary.write("01_load_and_check")


if __name__ == "__main__":
    main()
