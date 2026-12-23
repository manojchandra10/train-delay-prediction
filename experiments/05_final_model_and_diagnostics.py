"""Stage 5. Error analysis, final predictions for the test journeys, and what the official scores imply.

Outputs
    results/predictions/trains_predictions_rebuild.csv   (465 rows, header "prediction", order of the test list)
    results/raw/05_*.csv, results/figures/fig05_*.png
"""
import importlib.util
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trains import blend, config, evaluation, features, models, plotting  # noqa: E402
from trains.reporting import Summary, ensure_folders, save_table  # noqa: E402

spec = importlib.util.spec_from_file_location("stage4", Path(__file__).with_name("04_model_development.py"))
stage4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage4)
stage3 = stage4.stage3

DELAY_BINS = [-300, 0, 100, 200, 400, 600, 4000]
SUBMISSION_FILES = {                       # saved by the group, with the official score of each from the group report
    "week 2": ("trains_group_F_week2.csv", 32505),
    "week 3": ("trains_group_F_week_3.csv", 30239),
    "week 4": ("trains_group_F_week4.csv", 28947),
    "week 5": ("trains_prediction_group_F_week5.csv", 28078),
    "final": ("trians_group_F_final.csv", 28416),
}


def test_table():
    """Feature table for the test journeys, with the same columns as the training table."""
    journeys = pd.read_parquet(config.DATA_PROCESSED / "journeys.parquet")
    week5 = pd.read_parquet(config.DATA_PROCESSED / "features_week5.parquet")
    rebuilt = pd.read_parquet(config.DATA_PROCESSED / "features_rebuilt.parquet")
    test = journeys[journeys["split"] == "test"].reset_index(drop=True)
    table = week5[week5["split"] == "test"].reset_index(drop=True)
    extra = rebuilt[rebuilt["split"] == "test"].reset_index(drop=True)
    for column in extra.columns:
        if column not in table.columns:
            table[column] = extra[column]
    table["hour_key"], table["day_key"] = test["hour"], test["day"]
    return table, test


def profile_over_repeats(y, out_of_fold):
    """Error profile averaged over the repeats of the cross-validation."""
    return pd.DataFrame([evaluation.error_profile(y, out_of_fold[r]) for r in range(out_of_fold.shape[0])]).mean()


def figure_errors(y, final, by_band):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.6, 3.9))
    prediction = final.mean(axis=0)
    left.scatter(prediction.clip(-500, 1800), np.clip(y, -500, 1800), s=6, color=plotting.NEUTRAL, alpha=0.6, rasterized=True)
    left.plot([-500, 1800], [-500, 1800], color=plotting.INK_SOFT, lw=0.9, ls="--")
    order = np.argsort(prediction)
    groups = np.array_split(order, 20)
    left.plot([prediction[g].mean() for g in groups], [y[g].mean() for g in groups], marker="o", ms=4, color=plotting.BLUE,
              label="Mean outcome in 20 equal groups of predictions")
    left.set_xlabel("Out-of-fold prediction, seconds"); left.set_ylabel("Delay at Nottingham, seconds")
    left.set_title("Predictions are well calibrated on average"); left.legend(loc="upper left")
    x = np.arange(len(by_band))
    right.bar(x, by_band["rmse_s"], width=0.62, color=plotting.BLUE)
    for xi, (value, n) in enumerate(zip(by_band["rmse_s"], by_band["journeys"])):
        right.text(xi, value + 6, f"{value:.0f} s\nn = {n}", ha="center", fontsize=8.5, color=plotting.INK)
    right.set_xticks(x); right.set_xticklabels(by_band["sheffield_delay_band"], fontsize=8.5)
    right.set_ylim(0, by_band["rmse_s"].max() * 1.25)
    right.set_xlabel("Delay at Sheffield, seconds"); right.set_ylabel("RMSE, seconds")
    right.set_title("The error grows with the delay at Sheffield")
    fig.tight_layout()
    return plotting.save(fig, config.RESULTS_FIG, "fig05a_error_analysis")


def main():
    warnings.filterwarnings("ignore")
    ensure_folders()
    plotting.use_style()
    summary = Summary("STAGE 5. FINAL MODEL, DIAGNOSTICS AND THE HIDDEN TEST SET")
    table, y = stage3.load()
    saved = np.load(config.DATA_PROCESSED / "out_of_fold_predictions.npz")
    reference, final = saved["reference"], saved["final"]

    # --- Error profile ------------------------------------------------------
    profile = pd.DataFrame({"R model": profile_over_repeats(y, reference), "Final blend": profile_over_repeats(y, final)})
    save_table(profile, "05_error_profile", index=True)
    summary.add("Error profile from out-of-fold predictions, mean of ten repeats (seconds unless stated)", profile)

    error = y[None, :] - final
    band = pd.cut(table["shef_delay"], DELAY_BINS)
    by_band = pd.DataFrame({
        "journeys": band.value_counts().sort_index(),
        "rmse_s": [np.sqrt((error[:, (band == b).to_numpy()] ** 2).mean()) for b in band.cat.categories],
        "bias_s": [error[:, (band == b).to_numpy()].mean() for b in band.cat.categories],
        "share_of_squared_error": [(error[:, (band == b).to_numpy()] ** 2).sum() / (error ** 2).sum() for b in band.cat.categories]})
    by_band.insert(0, "sheffield_delay_band", [f"{int(b.left)} to {int(b.right)}" for b in band.cat.categories])
    save_table(by_band, "05_error_by_sheffield_delay")
    summary.add("Error of the final blend by delay at Sheffield", by_band.round(3))

    by_hour = pd.DataFrame({"journeys": table.groupby("hour_key").size(),
                            "rmse_s": [np.sqrt((error[:, (table["hour_key"] == h).to_numpy()] ** 2).mean()) for h in sorted(table["hour_key"].unique())],
                            "bias_s": [error[:, (table["hour_key"] == h).to_numpy()].mean() for h in sorted(table["hour_key"].unique())]})
    save_table(by_hour, "05_error_by_hour", index=True)
    summary.add("Error of the final blend by hour", by_hour.round(1).T)

    squared = (error ** 2).mean(axis=0)
    worst = np.argsort(-squared)
    concentration = pd.DataFrame([{
        "journeys": len(y), "share_of_squared_error_from_worst_1_percent": squared[worst[:19]].sum() / squared.sum(),
        "share_from_worst_5_percent": squared[worst[:93]].sum() / squared.sum(),
        "mse_all": squared.mean(), "mse_without_worst_1_percent": squared[worst[19:]].mean(),
        "mean_increment_of_worst_1_percent_s": float((y - table["shef_delay"].to_numpy())[worst[:19]].mean())}])
    save_table(concentration, "05_error_concentration")
    summary.add("How concentrated the squared error is", concentration.T)

    mae_test = pd.DataFrame([evaluation.corrected_paired_test(pd.read_csv(config.RESULTS_RAW / "04_cv_fold_scores.csv"), name, stage4.REFERENCE, metric="mae")
                             for name in (stage4.FINAL, "Rebuilt features, XGBoost with Huber loss")])
    save_table(mae_test, "05_mae_tests_against_r_model")
    summary.add("Paired difference in mean absolute error against the R model (seconds, negative is better)",
                mae_test[["model", "mean_difference", "ci_low", "ci_high", "p_value", "share_of_folds_better"]].round(3))

    # --- Fit on all training journeys and predict the test journeys ---------
    core, _, _, members = stage4.build_candidates()
    test_features, test_journeys = test_table()
    combined = pd.concat([table, test_features], ignore_index=True)
    train_rows, test_rows = np.arange(len(table)), np.arange(len(table), len(combined))
    y_all = np.concatenate([y, np.full(len(test_features), np.nan)])
    member_predictions = pd.DataFrame({name: core[name].fit_predict(combined, y_all, train_rows, test_rows) for name in members})
    prediction = member_predictions.mean(axis=1).to_numpy()
    r_model_prediction = core[stage4.REFERENCE].fit_predict(combined, y_all, train_rows, test_rows)
    folder = config.RESULTS_RAW.parent / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"prediction": prediction}).to_csv(folder / "trains_predictions_rebuild.csv", index=False)
    described = pd.DataFrame({"final blend": pd.Series(prediction).describe(), "R model refitted in Python": pd.Series(r_model_prediction).describe(),
                              "Sheffield delay of the test journeys": test_journeys["shef_delay"].describe(),
                              "training Nottingham delay": pd.Series(y).describe()})
    save_table(described, "05_test_prediction_summary", index=True)
    summary.add("Predictions for the 465 test journeys (seconds)", described.round(1))
    summary.add("Agreement between the four members on the test journeys (correlation)", member_predictions.corr().round(3))

    importance = pd.Series(models.xgb_model(objective="reg:pseudohubererror", huber_slope=stage4.HUBER_SLOPE).fit(
        table[[c for g in features.FEATURE_GROUPS.values() for c in g]], y - table["shef_delay"].to_numpy()).get_booster().get_score(importance_type="gain"))
    importance = (importance / importance.sum()).sort_values(ascending=False).rename("share_of_gain").rename_axis("feature").reset_index()
    save_table(importance, "05_feature_importance_gain")
    summary.add("Share of split gain in the boosted model on the rebuilt features (top 10)", importance.head(10).round(3))

    # --- What the official scores say about the hidden test set -------------
    if all((config.SUBMISSIONS_DIR / name).exists() for name, _ in SUBMISSION_FILES.values()):
        files = pd.DataFrame({key: pd.read_csv(config.SUBMISSIONS_DIR / name).iloc[:, 0].to_numpy() for key, (name, _) in SUBMISSION_FILES.items()})
        scores = {key: score for key, (_, score) in SUBMISSION_FILES.items()}
        as_saved = blend.error_gram(files, scores)
        check = [{"files": "as saved", "consistent_with_scores": blend.is_consistent(as_saved),
                  "smallest_eigenvalue": float(np.linalg.eigvalsh(as_saved.to_numpy()).min()),
                  "correlation_week_4_with_week_5": float(files["week 4"].corr(files["week 5"]))}]
        # The saved week 4 file is ordered by hour. Put it back into the order of the test list.
        by_hour_order = test_journeys.sort_values("hour", kind="stable").index.to_numpy()
        restored = files.copy()
        restored.loc[by_hour_order, "week 4"] = files["week 4"].to_numpy()
        gram = blend.error_gram(restored, scores)
        check.append({"files": "week 4 put back into test order", "consistent_with_scores": blend.is_consistent(gram),
                      "smallest_eigenvalue": float(np.linalg.eigvalsh(gram.to_numpy()).min()),
                      "correlation_week_4_with_week_5": float(restored["week 4"].corr(restored["week 5"]))})
        check = pd.DataFrame(check)
        save_table(check, "05_submission_consistency")
        summary.add("Consistency of the saved submissions with their official scores", check)

        names = list(restored.columns)
        weight = lambda chosen: [1 / len(chosen) if name in chosen else 0.0 for name in names]   # noqa: E731
        best_weights, best_score = blend.best_convex_weights(gram)
        exact = pd.DataFrame([
            {"blend": "week 5 alone (best single submission)", "exact_test_mse": scores["week 5"]},
            {"blend": "week 4 and week 5, equal weights", "exact_test_mse": blend.blend_mse(gram, weight(["week 4", "week 5"]))},
            {"blend": "weeks 3, 4 and 5, equal weights", "exact_test_mse": blend.blend_mse(gram, weight(["week 3", "week 4", "week 5"]))},
            {"blend": "all five, equal weights", "exact_test_mse": blend.blend_mse(gram, weight(names))},
            {"blend": "best weights found with the test scores (optimistic)", "exact_test_mse": best_score},
        ])
        exact["change_from_week_5"] = exact["exact_test_mse"] / scores["week 5"] - 1
        save_table(exact, "05_exact_scores_of_blends")
        save_table(best_weights.rename("weight").reset_index(), "05_best_blend_weights")
        summary.add("Hidden-test MSE of blends of the group's submissions, computed exactly from the official scores", exact.round(4))

        bound = blend.bounds_for_new_prediction(restored, gram, prediction)
        agreement = pd.DataFrame({"correlation_with_rebuild": [float(np.corrcoef(prediction, restored[name])[0, 1]) for name in names],
                                  "rms_difference_s": [float(np.sqrt(np.mean((prediction - restored[name]) ** 2))) for name in names]}, index=names)
        save_table(agreement, "05_agreement_with_group_submissions", index=True)
        bound_table = pd.DataFrame([{k: v for k, v in bound.items() if k != "weights"}])
        bound_table["python_refit_of_r_model_rms_difference_from_week_5_file_s"] = float(np.sqrt(np.mean((r_model_prediction - restored["week 5"]) ** 2)))
        save_table(bound_table, "05_bounds_for_rebuild_prediction")
        summary.add("Agreement of the rebuild's test predictions with the group's files", agreement.round(3))
        summary.add("Range that the official score of the rebuild must lie in (it cannot be narrowed without the labels)", bound_table.round(1).T)
    else:
        summary.add("Group submissions", "Not found in data/raw/group_submissions, so the analysis of official scores was skipped.")

    figure_errors(y, final, by_band)
    summary.write("05_final_model_and_diagnostics")


if __name__ == "__main__":
    main()
