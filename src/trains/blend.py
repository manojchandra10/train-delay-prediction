"""What scored submissions say about a hidden test set.

For predictions p and hidden truth y, write e = y - p for the error vector
and MSE(p) = mean(e * e). Two scored submissions p_j and p_k satisfy

    mean(e_j * e_k) = (MSE(p_j) + MSE(p_k) - mean((p_j - p_k) ** 2)) / 2

because e_j - e_k = p_k - p_j, which needs no labels. So the full matrix G of
error products follows from the official scores and the saved files. For
weights w that sum to one, the blend sum(w_k * p_k) has error sum(w_k * e_k)
and therefore the exact score

    MSE(blend) = w' G w

without access to y. G must be positive semi-definite. If it is not, a saved
file is not the file that was scored, or its rows are in another order.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def error_gram(predictions, scores):
    """Matrix of mean error products between scored submissions.

    predictions  DataFrame, one column per submission
    scores       dict or Series of official MSE values with the same names
    """
    names = list(predictions.columns)
    m = np.array([scores[name] for name in names], dtype=float)
    p = predictions.to_numpy(dtype=float)
    differences = np.array([[np.mean((p[:, a] - p[:, b]) ** 2) for b in range(len(names))] for a in range(len(names))])
    return pd.DataFrame((m[:, None] + m[None, :] - differences) / 2, index=names, columns=names)


def is_consistent(gram, tolerance=1e-6):
    """True when the matrix could come from real error vectors (no negative eigenvalue)."""
    return bool(np.linalg.eigvalsh(gram.to_numpy()).min() >= -tolerance)


def blend_mse(gram, weights):
    """Exact hidden-test MSE of a blend whose weights sum to one."""
    w = np.asarray(weights, dtype=float)
    if not np.isclose(w.sum(), 1.0):
        raise ValueError("the weights must sum to one")
    return float(w @ gram.to_numpy() @ w)


def best_convex_weights(gram):
    """Weights in [0, 1] summing to one with the lowest score. Chosen with the test scores, so optimistic."""
    k = len(gram)
    result = minimize(lambda w: blend_mse(gram, w / w.sum()), np.full(k, 1 / k), bounds=[(0, 1)] * k,
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    return pd.Series(result.x, index=gram.index), float(result.fun)


def bounds_for_new_prediction(predictions, gram, new):
    """Range in which the hidden-test MSE of a new prediction must lie.

    The new prediction is split into its closest point in the affine span of
    the scored submissions, whose score is exact, and a remainder r that is
    orthogonal to the span. The cross term between r and the unknown part of
    the error is bounded by the Cauchy-Schwarz inequality.
    """
    p = predictions.to_numpy(dtype=float)
    base, directions = p[:, 0], p[:, 1:] - p[:, [0]]
    coefficients, *_ = np.linalg.lstsq(directions, np.asarray(new, dtype=float) - base, rcond=None)
    weights = np.concatenate([[1 - coefficients.sum()], coefficients])
    projection = p @ weights
    remainder = float(np.mean((np.asarray(new) - projection) ** 2))
    span_mse = blend_mse(gram, weights)
    ones = np.ones(len(gram))
    inverse = np.linalg.pinv(gram.to_numpy())
    floor = float(1 / (ones @ inverse @ ones))          # lowest score reachable inside the span
    half_width = 2 * np.sqrt(remainder * floor)
    return {"mse_of_closest_blend": span_mse, "rms_distance_from_span_s": float(np.sqrt(remainder)),
            "lower_bound": span_mse + remainder - half_width, "upper_bound": span_mse + remainder + half_width,
            "weights": pd.Series(weights, index=predictions.columns)}
