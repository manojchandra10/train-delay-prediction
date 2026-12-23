"""Stage 3. Baselines, a re-creation of the group's R model, and an audit of its design.

Outputs
    results/raw/03_*.csv, results/figures/fig03_*.png
"""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trains import config, evaluation, features, models, plotting  # noqa: E402
from trains.evaluation import Candidate  # noqa: E402
from trains.reporting import Summary, ensure_folders, save_table  # noqa: E402

R_SPLIT_FRACTIONS = (0.6, 0.7, 0.8, 0.9)     # the R code trains on the first 60, 70, 80 and 90% of the rows
R_CV_ROUNDS = 300                            # boosting rounds used in the R cross-validation
R_REPORTED_RMSE_MIN = 2.56                   # figure in the group report for this split
OFFICIAL_TEST_MSE = {"week 2 (random forest)": 32505, "week 3": 30239, "week 4 (random forest)": 28947,
                     "week 5 (XGBoost)": 28078, "final resubmission": 28416}
N_ORDERINGS = 100                            # random row orders used to see how much the R split depends on the order
REFERENCE = "R model, hour mean learned inside folds"


def load():
    journeys = pd.read_parquet(config.DATA_PROCESSED / "journeys.parquet")
    week5 = pd.read_parquet(config.DATA_PROCESSED / "features_week5.parquet")
    rebuilt = pd.read_parquet(config.DATA_PROCESSED / "features_rebuilt.parquet")
    train = journeys[journeys["split"] == "train"].reset_index(drop=True)
    table = week5[week5["split"] == "train"].reset_index(drop=True)
    extra = rebuilt[rebuilt["split"] == "train"].reset_index(drop=True)
    for column in extra.columns:
        if column not in table.columns:
            table[column] = extra[column]
    table["hour_key"], table["day_key"] = train["hour"], train["day"]
    y = train["nott_delay"].to_numpy()
    # The R code computes this from every training row before any split.
    table["hour_mean_all_rows"] = pd.Series(y - table["shef_delay"].to_numpy()).groupby(table["hour_key"]).transform("mean").to_numpy()
    # Historical deviations as intended, matched on weekday and hour, with a real Nottingham term.
    table["fixed_shef_trains_dev"], table["fixed_shef_delay_dev"] = table["sheffield_trains_dev"], table["sheffield_av_delay_dev"]
    table["fixed_nott_trains_dev"], table["fixed_nott_delay_dev"] = table["nottingham_trains_dev"], table["nottingham_av_delay_dev"]
    table["fixed_network_trains_dev"] = table["sheffield_trains_dev"] + table["nottingham_trains_dev"]
    table["fixed_network_delay_dev"] = table["sheffield_av_delay_dev"] + table["nottingham_av_delay_dev"]
    return table, y


def r_split_rmse(table, y, columns, encoders, order=None):
    """RMSE in minutes on the four blocks of the R validation scheme, for a given row order."""
    order = np.arange(len(y)) if order is None else order
    n = len(y)
    cuts = [int(np.floor(fraction * n)) for fraction in R_SPLIT_FRACTIONS] + [n]
    candidate = Candidate("r split", columns, lambda: models.xgb_model(n_estimators=R_CV_ROUNDS), encoders=encoders)
    blocks = []
    for start, end in zip(cuts[:-1], cuts[1:]):
        prediction = candidate.fit_predict(table, y, order[:start], order[start:end])
        blocks.append(np.sqrt(np.mean((y[order[start:end]] - prediction) ** 2)) / 60)
    return blocks


def figure_ladder(summary_table, names):
    fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(names) + 1.3))
    values = summary_table.loc[names, "rmse_s"]
    colours = [plotting.ORANGE if name == REFERENCE else plotting.BLUE for name in names]
    ax.barh(range(len(names)), values, color=colours, height=0.62)
    for i, value in enumerate(values):
        ax.text(value + 3, i, f"{value:.0f} s", va="center", fontsize=9, color=plotting.INK)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=9, color=plotting.INK); ax.invert_yaxis()
    ax.set_xlim(0, values.max() * 1.12); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Cross-validated RMSE, seconds (10 repeats of 5-fold)")
    ax.set_title("From the simplest forecast to the group's R model")
    return plotting.save(fig, config.RESULTS_FIG, "fig03a_baseline_ladder")


def figure_split(orderings, original, repeated_rmse_min, official_rmse_min):
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.hist(orderings, bins=20, color=plotting.NEUTRAL, edgecolor="white", linewidth=0.4)
    for value, colour, label, height in ((original, plotting.ORANGE, f"order in the file, {original:.2f}", 0.92),
                                         (repeated_rmse_min, plotting.BLUE, f"repeated 5-fold, {repeated_rmse_min:.2f}", 0.80),
                                         (official_rmse_min, plotting.INK, f"official hidden test, {official_rmse_min:.2f}", 0.68)):
        ax.axvline(value, color=colour, lw=1.8)
        ax.text(value, height, " " + label, transform=ax.get_xaxis_transform(), fontsize=8.5, color=plotting.INK)
    ax.set_xlabel("Mean RMSE over the four validation blocks, minutes"); ax.set_ylabel("Random row orders")
    ax.set_title("The four-block validation of the R code depends on the row order")
    return plotting.save(fig, config.RESULTS_FIG, "fig03b_split_dependence")


def main():
    warnings.filterwarnings("ignore")
    ensure_folders()
    plotting.use_style()
    summary = Summary("STAGE 3. BASELINES AND AUDIT OF THE R MODEL")
    table, y = load()
    splits = evaluation.cv_splits(len(y))
    week5 = [column for group in features.WEEK5_GROUPS.values() for column in group]
    row_order = features.WEEK5_GROUPS["row order"]
    history = features.WEEK5_GROUPS["historical deviation"]
    hour_inside = {"hour_mean_increment": (["hour_key"], 0.0)}
    without_order = [c for c in week5 if c not in row_order]

    baselines = [
        Candidate("Mean of the training delays", ["shef_delay"], models.mean_model, target="direct"),
        Candidate("Persistence (Nottingham delay = Sheffield delay)", ["shef_delay"], models.zero_model),
        Candidate("Sheffield delay + mean change", ["shef_delay"], models.mean_model),
        Candidate("Straight line on Sheffield delay", ["shef_delay"], models.linear_model, target="direct"),
        Candidate("Sheffield delay + mean change for the hour", [], lambda: models.ColumnRegressor("hour_mean"),
                  encoders={"hour_mean": (["hour_key"], 0.0)}),
        Candidate("Broken stick on Sheffield delay", ["shef_delay"], lambda: models.BrokenStickRegressor((0, 200)), target="direct"),
    ]
    r_variants = [
        Candidate("R model as written (hour mean from all rows)", week5 + ["hour_mean_all_rows"], models.xgb_model),
        Candidate(REFERENCE, week5, models.xgb_model, encoders=hour_inside),
        Candidate("R model without the four row-order features", without_order, models.xgb_model, encoders=hour_inside),
        Candidate("R model with history matched on weekday and hour",
                  [c for c in week5 if c not in history] + ["fixed_" + c for c in history], models.xgb_model, encoders=hour_inside),
        Candidate("R model without the hour-mean feature", week5, models.xgb_model),
        Candidate("R model on journey summaries, delay dynamics and hour mean only",
                  features.WEEK5_GROUPS["journey summaries"] + features.WEEK5_GROUPS["delay dynamics"], models.xgb_model,
                  encoders=hour_inside),
    ]
    ablations = [Candidate(f"R model without group: {group}", [c for c in week5 if c not in columns or c == "shef_delay"],
                           models.xgb_model, encoders=hour_inside)
                 for group, columns in features.WEEK5_GROUPS.items() if group != "row order"]

    scores = []
    for candidate in baselines + r_variants + ablations:
        fold_scores, _ = evaluation.cross_validate(candidate, table, y, splits)
        scores.append(fold_scores)
        print(f"{candidate.name:<58} MSE {fold_scores['mse'].mean():9.0f}", flush=True)
    scores = pd.concat(scores, ignore_index=True)
    save_table(scores, "03_cv_fold_scores")
    table_summary = evaluation.summarise(scores)
    save_table(table_summary, "03_cv_summary", index=True)
    summary.add(f"Cross-validated error, {config.CV_REPEATS} repeats of {config.CV_FOLDS}-fold (MSE in seconds squared)", table_summary.round(2))

    tests = pd.DataFrame([evaluation.corrected_paired_test(scores, name, REFERENCE) for name in scores["model"].unique() if name != REFERENCE])
    tests["p_holm"] = evaluation.holm_adjust(tests["p_value"])
    save_table(tests, "03_paired_tests_against_r_model")
    summary.add(f"Paired difference in MSE against '{REFERENCE}' (corrected resampled t-test, negative is better)",
                tests[["model", "mean_difference", "ci_low", "ci_high", "p_value", "p_holm", "share_of_folds_better"]].round(3))

    # --- The validation scheme of the R code --------------------------------
    as_written = week5 + ["hour_mean_all_rows"]
    blocks = r_split_rmse(table, y, as_written, {})
    rng = np.random.default_rng(config.RANDOM_STATE)
    orderings = np.array([np.mean(r_split_rmse(table, y, as_written, {}, rng.permutation(len(y)))) for _ in range(N_ORDERINGS)])
    repeated = float(np.sqrt(table_summary.loc["R model as written (hour mean from all rows)", "mse"]) / 60)
    official = float(np.sqrt(OFFICIAL_TEST_MSE["week 5 (XGBoost)"]) / 60)
    split = pd.DataFrame([{
        "rmse_min_block_1": blocks[0], "rmse_min_block_2": blocks[1], "rmse_min_block_3": blocks[2], "rmse_min_block_4": blocks[3],
        "mean_of_four_blocks": float(np.mean(blocks)), "figure_in_group_report": R_REPORTED_RMSE_MIN,
        "mean_over_random_row_orders": float(orderings.mean()), "sd_over_random_row_orders": float(orderings.std(ddof=1)),
        "share_of_random_orders_with_a_lower_value": float((orderings < np.mean(blocks)).mean()),
        "repeated_5_fold_rmse_min": repeated, "official_hidden_test_rmse_min": official}])
    save_table(split, "03_r_validation_scheme")
    save_table(pd.DataFrame({"mean_rmse_min": orderings}), "03_r_split_over_random_orders")
    summary.add("The four-block validation of the R code, re-run in Python (RMSE in minutes)", split.T)
    official_table = pd.DataFrame({"official_test_mse": OFFICIAL_TEST_MSE})
    official_table["rmse_s"] = np.sqrt(official_table["official_test_mse"])
    official_table["rmse_min"] = official_table["rmse_s"] / 60
    save_table(official_table, "03_official_scores_of_group_submissions", index=True)
    summary.add("Official hidden-test scores of the group's submissions (from the group report, not results of this rebuild)", official_table.round(2))

    figure_ladder(table_summary, [c.name for c in baselines] + [REFERENCE])
    figure_split(orderings, float(np.mean(blocks)), repeated, official)
    summary.write("03_baselines_and_r_audit")


if __name__ == "__main__":
    main()
