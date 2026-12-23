"""The identity that gives exact hidden-test scores for blends of scored submissions."""
import numpy as np
import pandas as pd
import pytest

from trains import blend


@pytest.fixture
def scored():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 300, 465)
    predictions = pd.DataFrame({name: y + rng.normal(0, spread, 465) for name, spread in (("a", 160), ("b", 170), ("c", 180), ("d", 200))})
    scores = {name: float(np.mean((y - predictions[name]) ** 2)) for name in predictions}
    return y, predictions, scores


def test_blend_score_is_exact_without_the_labels(scored):
    y, predictions, scores = scored
    gram = blend.error_gram(predictions, scores)
    for weights in ([0.25] * 4, [0.5, 0.5, 0, 0], [1.4, -0.4, 0, 0], [0.1, 0.2, 0.3, 0.4]):
        truth = float(np.mean((y - predictions.to_numpy() @ np.array(weights)) ** 2))
        assert blend.blend_mse(gram, weights) == pytest.approx(truth, rel=1e-10)


def test_weights_must_sum_to_one(scored):
    _, predictions, scores = scored
    with pytest.raises(ValueError):
        blend.blend_mse(blend.error_gram(predictions, scores), [0.5, 0.2, 0.1, 0.1])


def test_a_reordered_file_is_detected(scored):
    _, predictions, scores = scored
    assert blend.is_consistent(blend.error_gram(predictions, scores))
    shuffled = predictions.copy()
    shuffled["c"] = np.sort(shuffled["c"].to_numpy())           # same values, wrong row order
    assert not blend.is_consistent(blend.error_gram(shuffled, scores))


def test_best_weights_do_not_score_worse_than_equal_weights(scored):
    _, predictions, scores = scored
    gram = blend.error_gram(predictions, scores)
    weights, best = blend.best_convex_weights(gram)
    assert weights.sum() == pytest.approx(1.0) and (weights >= -1e-9).all()
    assert best <= blend.blend_mse(gram, [0.25] * 4) + 1e-6


def test_bounds_contain_the_true_score_of_a_new_prediction(scored):
    y, predictions, scores = scored
    gram = blend.error_gram(predictions, scores)
    rng = np.random.default_rng(5)
    for spread in (20, 80, 200):
        new = y + rng.normal(0, 165, 465) + rng.normal(0, spread, 465)
        bounds = blend.bounds_for_new_prediction(predictions, gram, new)
        truth = float(np.mean((y - new) ** 2))
        assert bounds["lower_bound"] <= truth <= bounds["upper_bound"]
    inside = predictions.to_numpy() @ np.array([0.4, 0.3, 0.2, 0.1])
    exact = blend.bounds_for_new_prediction(predictions, gram, inside)
    assert exact["rms_distance_from_span_s"] == pytest.approx(0, abs=1e-6)
    assert exact["lower_bound"] == pytest.approx(exact["upper_bound"], rel=1e-6)
