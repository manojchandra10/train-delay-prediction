"""Cross-validation, the paired test and the small models."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from trains import evaluation, models
from trains.evaluation import Candidate


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 300
    table = pd.DataFrame({"shef_delay": rng.normal(100, 150, n), "hour_key": rng.integers(7, 11, n), "noise": rng.normal(size=n)})
    y = np.maximum(-250.0, table["shef_delay"].to_numpy() - 300) + 20 * (table["hour_key"].to_numpy() == 8) + rng.normal(0, 30, n)
    return table, y


def test_every_row_is_tested_once_in_each_repeat():
    splits = evaluation.cv_splits(103, folds=5, repeats=3, seed=1)
    for repeat in range(3):
        tested = np.concatenate([test for r, _, _, test in splits if r == repeat])
        assert sorted(tested) == list(range(103))
    assert all(len(set(train) & set(test)) == 0 for _, _, train, test in splits)


def test_increment_target_adds_the_sheffield_delay_back(toy):
    table, y = toy
    train, test = np.arange(200), np.arange(200, 300)
    persistence = Candidate("p", ["shef_delay"], models.zero_model).fit_predict(table, y, train, test)
    assert persistence == pytest.approx(table["shef_delay"].to_numpy()[test])
    shifted = Candidate("m", ["shef_delay"], models.mean_model).fit_predict(table, y, train, test)
    expected = table["shef_delay"].to_numpy()[test] + (y[train] - table["shef_delay"].to_numpy()[train]).mean()
    assert shifted == pytest.approx(expected)


def test_target_means_are_learned_from_training_rows_only(toy):
    table, y = toy
    train, test = np.arange(200), np.arange(200, 300)
    candidate = Candidate("h", [], lambda: models.ColumnRegressor("hour_mean"), encoders={"hour_mean": (["hour_key"], 0.0)})
    before = candidate.fit_predict(table, y, train, test)
    corrupted = y.copy()
    corrupted[test] = 1e9                                   # if test labels leaked into the encoding, predictions would move
    after = candidate.fit_predict(table, corrupted, train, test)
    assert before == pytest.approx(after)


def test_corrected_test_matches_the_formula():
    rng = np.random.default_rng(1)
    base = pd.DataFrame({"repeat": np.repeat(range(4), 5), "fold": np.tile(range(5), 4), "n_train": 80, "n_test": 20})
    a = base.assign(model="a", mse=rng.normal(100, 5, 20), mae=1.0)
    b = base.assign(model="b", mse=a["mse"] + rng.normal(3, 2, 20), mae=1.0)
    result = evaluation.corrected_paired_test(pd.concat([a, b]), "b", "a")
    d = b["mse"].to_numpy() - a["mse"].to_numpy()
    se = np.sqrt((1 / 20 + 20 / 80) * d.var(ddof=1))
    assert result["mean_difference"] == pytest.approx(d.mean())
    assert result["t"] == pytest.approx(d.mean() / se)
    assert result["p_value"] == pytest.approx(2 * stats.t.sf(abs(d.mean() / se), 19))
    plain = stats.ttest_rel(b["mse"], a["mse"]).pvalue
    assert result["p_value"] > plain                         # the correction makes the test more cautious


def test_holm_adjustment():
    assert evaluation.holm_adjust([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_broken_stick_recovers_a_change_of_slope():
    x = pd.DataFrame({"shef_delay": np.linspace(-200, 800, 400)})
    y = -250 + np.maximum(0, x["shef_delay"] - 100)
    model = models.BrokenStickRegressor(knots=(100,)).fit(x, y)
    assert model.predict(pd.DataFrame({"shef_delay": [-100.0, 100.0, 600.0]})) == pytest.approx([-250, -250, 250], abs=1e-6)
    straight = models.linear_model().fit(x, y)
    assert np.mean((straight.predict(x) - y) ** 2) > 100


def test_blend_scores_equal_scores_of_averaged_predictions(toy):
    table, y = toy
    splits = evaluation.cv_splits(len(y), folds=4, repeats=2, seed=3)
    a = Candidate("a", ["shef_delay"], models.mean_model)
    b = Candidate("b", ["shef_delay"], lambda: models.BrokenStickRegressor((0, 200)), target="direct")
    blend = evaluation.Blend("blend", [a, b])
    direct, _ = evaluation.cross_validate(blend, table, y, splits)
    _, oof_a = evaluation.cross_validate(a, table, y, splits)
    _, oof_b = evaluation.cross_validate(b, table, y, splits)
    averaged = evaluation.scores_from_predictions("blend", (oof_a + oof_b) / 2, y, splits)
    assert direct["mse"].to_numpy() == pytest.approx(averaged["mse"].to_numpy())


def test_inner_selection_picks_the_better_model(toy):
    table, y = toy
    good = Candidate("stick", ["shef_delay"], lambda: models.BrokenStickRegressor((0, 200)), target="direct")
    poor = Candidate("mean", ["shef_delay"], models.mean_model, target="direct")
    selection = evaluation.InnerSelection("chosen", [poor, good])
    selection.fit_predict(table, y, np.arange(200), np.arange(200, 300))
    assert selection.chosen == ["stick"]


def test_error_profile_separates_severe_journeys():
    y = np.array([0.0, 100.0, 900.0, 1500.0])
    profile = evaluation.error_profile(y, np.array([0.0, 0.0, 800.0, 1000.0]), severe=600)
    assert profile["n_severe"] == 2
    assert profile["mae_ordinary_s"] == pytest.approx(50.0) and profile["mae_severe_s"] == pytest.approx(300.0)
    assert profile["share_of_squared_error_from_severe"] == pytest.approx((100 ** 2 + 500 ** 2) / (100 ** 2 + 100 ** 2 + 500 ** 2))
