"""Stage 4. Rebuilt features, alternative models and blends, all scored on the same splits.

Outputs
    data/processed/out_of_fold_predictions.npz
    results/raw/04_*.csv, results/figures/fig04_*.png
"""
import importlib.util
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trains import config, evaluation, features, models, plotting  # noqa: E402
from trains.evaluation import Candidate, InnerSelection  # noqa: E402
from trains.reporting import Summary, ensure_folders, save_table  # noqa: E402

REFERENCE = "R model, hour mean learned inside folds"
FINAL = "Blend of four models (final)"
CONFIRMATION_SEED = 2026          # fresh splits, used once, for the final comparison only
HUBER_SLOPE = 300                 # seconds. Errors beyond this count linearly in the Huber loss.
INNER_OPTIONS = {                 # settings offered to the inner cross-validation
    "depth 3, 285 rounds (R settings)": {},
    "depth 2, 400 rounds": dict(max_depth=2, n_estimators=400),
    "depth 3, 150 rounds": dict(n_estimators=150),
    "depth 3, stronger L2 penalty": dict(reg_lambda=10),
    "depth 3, larger leaves": dict(min_child_weight=10),
    "depth 3, Huber loss": dict(objective="reg:pseudohubererror", huber_slope=HUBER_SLOPE),
}

spec = importlib.util.spec_from_file_location("stage3", Path(__file__).with_name("03_baselines_and_r_audit.py"))
stage3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage3)


def build_candidates():
    week5 = [column for group in features.WEEK5_GROUPS.values() for column in group]
    rebuilt = [column for group in features.FEATURE_GROUPS.values() for column in group]
    hour_inside = {"hour_mean_increment": (["hour_key"], 0.0)}
    without_order = [c for c in week5 if c not in features.WEEK5_GROUPS["row order"]]
    huber = dict(objective="reg:pseudohubererror", huber_slope=HUBER_SLOPE)

    core = {
        REFERENCE: Candidate(REFERENCE, week5, models.xgb_model, encoders=hour_inside),
        "R model without row-order features": Candidate("R model without row-order features", without_order, models.xgb_model, encoders=hour_inside),
        "Rebuilt features, XGBoost with R settings": Candidate("Rebuilt features, XGBoost with R settings", rebuilt, models.xgb_model),
        "Rebuilt features, XGBoost with Huber loss": Candidate("Rebuilt features, XGBoost with Huber loss", rebuilt, lambda: models.xgb_model(**huber)),
        "Rebuilt features, random forest": Candidate("Rebuilt features, random forest", rebuilt, models.forest_model),
        "Rebuilt features, ridge regression": Candidate("Rebuilt features, ridge regression", rebuilt, models.ridge_model),
        "Rebuilt features, XGBoost on the Nottingham delay directly": Candidate(
            "Rebuilt features, XGBoost on the Nottingham delay directly", rebuilt, models.xgb_model, target="direct"),
        "Broken stick, then XGBoost on the remainder": Candidate(
            "Broken stick, then XGBoost on the remainder", rebuilt, lambda: models.BrokenStickBoost((0, 200)), target="direct"),
        "Rebuilt features with weekday-and-hour target means": Candidate(
            "Rebuilt features with weekday-and-hour target means", rebuilt, models.xgb_model,
            encoders={"mean_change_for_hour": (["hour_key"], 10.0), "mean_change_for_weekday_hour": (["day_key", "hour_key"], 10.0)}),
    }
    ablations = [Candidate(f"Rebuilt features without group: {group}", [c for c in rebuilt if c not in columns], models.xgb_model)
                 for group, columns in features.FEATURE_GROUPS.items()]
    selection = InnerSelection("Rebuilt features, XGBoost settings chosen inside each fold",
                               [Candidate(name, rebuilt, lambda params=params: models.xgb_model(**params)) for name, params in INNER_OPTIONS.items()])
    blend_members = ["R model without row-order features", "Rebuilt features, XGBoost with Huber loss",
                     "Rebuilt features, random forest", "Broken stick, then XGBoost on the remainder"]
    return core, ablations, selection, blend_members


def figure_models(summary_table, tests, names):
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(names) + 1.4))
    reference = summary_table.loc[REFERENCE, "mse"]
    indexed = tests.set_index("model")
    for i, name in enumerate(names):
        if name == REFERENCE:
            ax.scatter([0], [i], s=46, color=plotting.ORANGE, zorder=3)
            continue
        row = indexed.loc[name]
        ax.plot([row["ci_low"], row["ci_high"]], [i, i], color=plotting.BLUE, lw=2)
        ax.scatter([row["mean_difference"]], [i], s=46, color=plotting.BLUE, zorder=3)
    ax.axvline(0, color=plotting.ORANGE, lw=1.2)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=9, color=plotting.INK); ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Difference in cross-validated MSE from the R model ({reference:,.0f}), with 95% interval. Left of zero is better")
    ax.set_title("No model is clearly better than the group's R model")
    return plotting.save(fig, config.RESULTS_FIG, "fig04a_model_differences")


def main():
    warnings.filterwarnings("ignore")
    ensure_folders()
    plotting.use_style()
    summary = Summary("STAGE 4. MODEL DEVELOPMENT")
    table, y = stage3.load()
    splits = evaluation.cv_splits(len(y))
    core, ablations, selection, blend_members = build_candidates()

    scores, out_of_fold = [], {}
    for candidate in list(core.values()) + ablations + [selection]:
        fold_scores, predictions = evaluation.cross_validate(candidate, table, y, splits)
        scores.append(fold_scores)
        out_of_fold[candidate.name] = predictions
        print(f"{candidate.name:<62} MSE {fold_scores['mse'].mean():9.0f}", flush=True)

    blends = {
        FINAL: blend_members,
        "Blend of the R model and the random forest": [REFERENCE, "Rebuilt features, random forest"],
    }
    for name, members in blends.items():
        out_of_fold[name] = np.mean([out_of_fold[member] for member in members], axis=0)
        scores.append(evaluation.scores_from_predictions(name, out_of_fold[name], y, splits))
    scores = pd.concat(scores, ignore_index=True)
    save_table(scores, "04_cv_fold_scores")
    table_summary = evaluation.summarise(scores)
    save_table(table_summary, "04_cv_summary", index=True)
    summary.add(f"Cross-validated error, {config.CV_REPEATS} repeats of {config.CV_FOLDS}-fold (MSE in seconds squared)", table_summary.round(2))

    tests = pd.DataFrame([evaluation.corrected_paired_test(scores, name, REFERENCE) for name in scores["model"].unique() if name != REFERENCE])
    tests["p_holm"] = evaluation.holm_adjust(tests["p_value"])
    save_table(tests, "04_paired_tests_against_r_model")
    summary.add("Paired difference in MSE against the R model (corrected resampled t-test, negative is better)",
                tests[["model", "mean_difference", "ci_low", "ci_high", "p_value", "p_holm", "share_of_folds_better"]].round(3))

    rebuilt_reference = "Rebuilt features, XGBoost with R settings"
    ablation_tests = pd.DataFrame([evaluation.corrected_paired_test(scores, c.name, rebuilt_reference) for c in ablations])
    ablation_tests["features_removed"] = [len(columns) for columns in features.FEATURE_GROUPS.values()]
    save_table(ablation_tests, "04_ablation_of_rebuilt_features")
    summary.add("Removing one feature group at a time from the rebuilt set (change in MSE, positive means the group helped)",
                ablation_tests[["model", "features_removed", "mean_difference", "ci_low", "ci_high", "p_value"]].round(3))

    chosen = pd.Series(selection.chosen).value_counts().rename("times_chosen").rename_axis("settings").reset_index()
    chosen["share"] = chosen["times_chosen"] / chosen["times_chosen"].sum()
    save_table(chosen, "04_settings_chosen_by_inner_cv")
    summary.add(f"Settings chosen by the inner cross-validation in {len(selection.chosen)} outer folds", chosen)

    # --- Confirmation on fresh splits ---------------------------------------
    fresh = evaluation.cv_splits(len(y), seed=CONFIRMATION_SEED)
    confirm_scores, confirm_predictions = [], {}
    for name in [REFERENCE] + blend_members:
        fold_scores, predictions = evaluation.cross_validate(core[name], table, y, fresh)
        confirm_scores.append(fold_scores)
        confirm_predictions[name] = predictions
    blend_prediction = np.mean([confirm_predictions[name] for name in blend_members], axis=0)
    confirm_scores.append(evaluation.scores_from_predictions(FINAL, blend_prediction, y, fresh))
    confirm_scores = pd.concat(confirm_scores, ignore_index=True)
    confirmation = evaluation.summarise(confirm_scores)
    confirmation_test = pd.DataFrame([evaluation.corrected_paired_test(confirm_scores, FINAL, REFERENCE)])
    save_table(confirmation, "04_confirmation_summary", index=True)
    save_table(confirmation_test, "04_confirmation_test")
    summary.add(f"Confirmation on fresh splits (seed {CONFIRMATION_SEED})", confirmation.round(2))
    summary.add("Final blend against the R model on the fresh splits", confirmation_test.round(3).T)

    np.savez_compressed(config.DATA_PROCESSED / "out_of_fold_predictions.npz", y=y,
                        reference=out_of_fold[REFERENCE], final=out_of_fold[FINAL],
                        broken_stick_boost=out_of_fold["Broken stick, then XGBoost on the remainder"])

    shown = [REFERENCE] + [name for name in core if name != REFERENCE] + [selection.name] + list(blends)
    figure_models(table_summary, tests, shown)
    summary.write("04_model_development")


if __name__ == "__main__":
    main()
