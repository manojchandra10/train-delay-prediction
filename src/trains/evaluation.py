"""Cross-validation, metrics and paired comparison of models.

Every model is scored on the Nottingham delay in seconds, whichever target
it was trained on. A model trained on the increment has the Sheffield delay
added back before scoring.
"""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import RepeatedKFold

from . import config
from .features import TargetMeanEncoder


@dataclass
class Candidate:
    """A model specification that can be fitted inside any training fold.

    features    columns of the feature table passed to the estimator
    make        function that returns a new, unfitted estimator
    target      "increment" (Nottingham delay minus Sheffield delay) or "direct"
    encoders    target means that must be learned inside the training fold, as a
                dict from the new column name to (category columns, smoothing)
    """
    name: str
    features: list
    make: Callable
    target: str = "increment"
    encoders: dict = field(default_factory=dict)

    def fit_predict(self, table, y, train, test):
        """Fit on the training rows and return Nottingham delay predictions for the test rows."""
        base = table["shef_delay"].to_numpy()
        target = y[train] - base[train] if self.target == "increment" else y[train]
        x_train, x_test = table.iloc[train][self.features].copy(), table.iloc[test][self.features].copy()
        for column, (keys, smoothing) in self.encoders.items():
            encoder = TargetMeanEncoder(keys, smoothing).fit(table.iloc[train], target)
            x_train[column], x_test[column] = encoder.transform(table.iloc[train]), encoder.transform(table.iloc[test])
        model = self.make().fit(x_train, target)
        prediction = np.asarray(model.predict(x_test), dtype=float)
        return prediction + base[test] if self.target == "increment" else prediction


def cv_splits(n, folds=config.CV_FOLDS, repeats=config.CV_REPEATS, seed=config.RANDOM_STATE):
    """Repeated K-fold splits as a list of (repeat, fold, train rows, test rows)."""
    splitter = RepeatedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    return [(i // folds, i % folds, train, test) for i, (train, test) in enumerate(splitter.split(np.arange(n)))]


def cross_validate(candidate, table, y, splits):
    """Score one candidate on every split. Returns fold scores and out-of-fold predictions."""
    rows = []
    n_repeats = max(repeat for repeat, _, _, _ in splits) + 1
    out_of_fold = np.full((n_repeats, len(y)), np.nan)
    for repeat, fold, train, test in splits:
        prediction = candidate.fit_predict(table, y, train, test)
        error = y[test] - prediction
        out_of_fold[repeat, test] = prediction
        rows.append({"model": candidate.name, "repeat": repeat, "fold": fold, "n_train": len(train), "n_test": len(test),
                     "mse": float(np.mean(error ** 2)), "mae": float(np.mean(np.abs(error)))})
    return pd.DataFrame(rows), out_of_fold


def summarise(fold_scores):
    """Mean score per model over all folds, with the spread across repeats."""
    per_repeat = fold_scores.groupby(["model", "repeat"])[["mse", "mae"]].mean()
    summary = fold_scores.groupby("model", sort=False).agg(mse=("mse", "mean"), mae=("mae", "mean"), folds=("mse", "size"))
    summary["rmse_s"] = np.sqrt(summary["mse"])
    summary["rmse_min"] = summary["rmse_s"] / 60
    summary["mse_sd_across_repeats"] = per_repeat["mse"].groupby("model").std()
    return summary[["mse", "mse_sd_across_repeats", "rmse_s", "rmse_min", "mae", "folds"]]


def corrected_paired_test(fold_scores, model, reference, metric="mse"):
    """Paired comparison of two models over the same repeated K-fold splits.

    Fold scores from repeated cross-validation are not independent, because
    the training sets overlap. The plain paired t-test is then too confident.
    This is the corrected resampled t-test of Nadeau and Bengio (2003), which
    inflates the variance by the factor 1/J + n_test/n_train, where J is the
    number of folds in total.
    """
    a = fold_scores[fold_scores["model"] == model].sort_values(["repeat", "fold"])
    b = fold_scores[fold_scores["model"] == reference].sort_values(["repeat", "fold"])
    difference = a[metric].to_numpy() - b[metric].to_numpy()
    j = len(difference)
    ratio = float((a["n_test"] / a["n_train"]).mean())
    mean, variance = difference.mean(), difference.var(ddof=1)
    standard_error = np.sqrt((1 / j + ratio) * variance)
    t = mean / standard_error if standard_error > 0 else 0.0
    half_width = stats.t.ppf(0.975, j - 1) * standard_error
    return {"model": model, "reference": reference, "mean_difference": mean, "ci_low": mean - half_width,
            "ci_high": mean + half_width, "t": t, "p_value": float(2 * stats.t.sf(abs(t), j - 1)),
            "share_of_folds_better": float((difference < 0).mean())}


def holm_adjust(p_values):
    """Holm step-down adjustment for a family of p-values."""
    p = np.asarray(p_values, dtype=float)
    order, m = np.argsort(p), len(p)
    adjusted, running = np.empty(m), 0.0
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def error_profile(y, prediction, severe=config.SEVERE_DELAY_SECONDS):
    """Error measures for one set of predictions, overall and for ordinary and severe journeys."""
    error = np.asarray(y) - np.asarray(prediction)
    absolute = np.abs(error)
    is_severe = np.asarray(y) > severe
    return {"mse": float(np.mean(error ** 2)), "rmse_s": float(np.sqrt(np.mean(error ** 2))), "mae_s": float(absolute.mean()),
            "p90_abs_error_s": float(np.quantile(absolute, 0.90)), "p95_abs_error_s": float(np.quantile(absolute, 0.95)),
            "p99_abs_error_s": float(np.quantile(absolute, 0.99)), "bias_s": float(error.mean()),
            "n_severe": int(is_severe.sum()), "mae_ordinary_s": float(absolute[~is_severe].mean()),
            "mae_severe_s": float(absolute[is_severe].mean()) if is_severe.any() else np.nan,
            "share_of_squared_error_from_severe": float((error[is_severe] ** 2).sum() / (error ** 2).sum())}


@dataclass
class Blend:
    """Equal-weight average of several candidates, each fitted on the same training rows."""
    name: str
    members: list

    def fit_predict(self, table, y, train, test):
        return np.mean([member.fit_predict(table, y, train, test) for member in self.members], axis=0)


@dataclass
class InnerSelection:
    """Chooses one of several candidates by cross-validation inside the training rows.

    The choice is made again in every outer fold, so the outer score includes
    the cost of choosing and is not flattered by it.
    """
    name: str
    options: list
    inner_folds: int = 3
    seed: int = config.RANDOM_STATE
    chosen: list = field(default_factory=list)

    def fit_predict(self, table, y, train, test):
        from sklearn.model_selection import KFold

        inner = list(KFold(self.inner_folds, shuffle=True, random_state=self.seed).split(train))
        scores = []
        for option in self.options:
            errors = [np.mean((y[train[b]] - option.fit_predict(table, y, train[a], train[b])) ** 2) for a, b in inner]
            scores.append(np.mean(errors))
        best = self.options[int(np.argmin(scores))]
        self.chosen.append(best.name)
        return best.fit_predict(table, y, train, test)


def scores_from_predictions(name, out_of_fold, y, splits):
    """Fold scores for predictions that are already out of fold, such as an average of several models."""
    rows = []
    for repeat, fold, train, test in splits:
        error = y[test] - out_of_fold[repeat, test]
        rows.append({"model": name, "repeat": repeat, "fold": fold, "n_train": len(train), "n_test": len(test),
                     "mse": float(np.mean(error ** 2)), "mae": float(np.mean(np.abs(error)))})
    return pd.DataFrame(rows)
