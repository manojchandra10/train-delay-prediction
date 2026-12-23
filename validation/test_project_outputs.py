"""Checks on the real outputs. They are skipped when the stages have not been run."""
import numpy as np
import pandas as pd
import pytest

from trains import config

RAW = config.RESULTS_RAW
needs_results = pytest.mark.skipif(not (RAW / "05_error_profile.csv").exists(), reason="run python run_all.py first")
needs_processed = pytest.mark.skipif(not (config.DATA_PROCESSED / "out_of_fold_predictions.npz").exists(),
                                     reason="data/processed is rebuilt by python run_all.py and is not shipped")


@needs_results
def test_prediction_file_has_the_challenge_format():
    predictions = pd.read_csv(RAW.parent / "predictions" / "trains_predictions_rebuild.csv")
    assert list(predictions.columns) == ["prediction"] and len(predictions) == config.N_TEST
    assert predictions["prediction"].notna().all() and predictions["prediction"].between(-600, 4000).all()


@needs_results
def test_python_rerun_of_the_r_validation_matches_the_group_report():
    split = pd.read_csv(RAW / "03_r_validation_scheme.csv").iloc[0]
    assert split["mean_of_four_blocks"] == pytest.approx(split["figure_in_group_report"], abs=0.02)


@needs_results
def test_every_model_is_scored_on_the_same_fifty_folds():
    scores = pd.concat([pd.read_csv(RAW / "03_cv_fold_scores.csv"), pd.read_csv(RAW / "04_cv_fold_scores.csv")])
    assert (scores.groupby("model").size() % (config.CV_FOLDS * config.CV_REPEATS) == 0).all()
    assert scores.groupby("model")["n_test"].apply(lambda s: s.iloc[:config.CV_FOLDS].sum()).eq(config.N_TRAIN).all()


@needs_results
def test_baseline_ladder_is_ordered_as_reported():
    summary = pd.read_csv(RAW / "03_cv_summary.csv", index_col=0)["mse"]
    assert summary["Persistence (Nottingham delay = Sheffield delay)"] > summary["Sheffield delay + mean change"] \
        > summary["Broken stick on Sheffield delay"] > summary["R model, hour mean learned inside folds"]


@needs_processed
def test_out_of_fold_predictions_reproduce_the_reported_score():
    saved = np.load(config.DATA_PROCESSED / "out_of_fold_predictions.npz")
    mse = np.mean((saved["y"][None, :] - saved["final"]) ** 2)
    reported = pd.read_csv(RAW / "04_cv_summary.csv", index_col=0).loc["Blend of four models (final)", "mse"]
    assert mse == pytest.approx(reported, rel=1e-3)
