"""Estimators used in the comparisons. Each factory returns a new, unfitted model."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from . import config

# Settings of the group's final R model (Week 5).
WEEK5_XGB = dict(objective="reg:squarederror", learning_rate=0.02, max_depth=3, subsample=0.7, colsample_bytree=0.8,
                 min_child_weight=3, gamma=0, n_estimators=285)


class ZeroRegressor(BaseEstimator, RegressorMixin):
    """Always predicts zero. With the increment as target this is the persistence forecast."""

    def fit(self, x, y):
        return self

    def predict(self, x):
        return np.zeros(len(x))


class ColumnRegressor(BaseEstimator, RegressorMixin):
    """Returns one input column unchanged. Used to score a target-mean encoding as a model."""

    def __init__(self, column):
        self.column = column

    def fit(self, x, y):
        return self

    def predict(self, x):
        return np.asarray(x[self.column], dtype=float)


def mean_model():
    return DummyRegressor(strategy="mean")


def zero_model():
    return ZeroRegressor()


def linear_model():
    return LinearRegression()


def ridge_model():
    """Ridge regression on standardised features. The penalty is chosen by leave-one-out inside the training fold."""
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))


def forest_model(n_estimators=500, max_features=0.33, min_samples_leaf=3, seed=config.RANDOM_STATE):
    return RandomForestRegressor(n_estimators=n_estimators, max_features=max_features, min_samples_leaf=min_samples_leaf,
                                 n_jobs=2, random_state=seed)


def xgb_model(seed=config.RANDOM_STATE, **overrides):
    """Gradient-boosted trees. Defaults are the Week 5 settings of the R model."""
    params = {**WEEK5_XGB, **overrides}
    return XGBRegressor(random_state=seed, n_jobs=2, tree_method="hist", **params)


class BrokenStickRegressor(BaseEstimator, RegressorMixin):
    """Piecewise-linear regression on the Sheffield delay.

    The mean Nottingham delay is flat for trains that reach Sheffield early
    and rises one for one for trains that are very late. A straight line
    cannot follow both parts. This model adds a change of slope at each knot,
    and can take further columns as ordinary linear terms.
    """

    def __init__(self, knots=(0, 200), extra=()):
        self.knots = knots
        self.extra = extra

    def _basis(self, x):
        delay = np.asarray(x["shef_delay"], dtype=float)
        columns = [delay] + [np.maximum(0.0, delay - knot) for knot in self.knots]
        columns += [np.asarray(x[name], dtype=float) for name in self.extra]
        return np.column_stack(columns)

    def fit(self, x, y):
        self.model_ = LinearRegression().fit(self._basis(x), y)
        return self

    def predict(self, x):
        return self.model_.predict(self._basis(x))


class BrokenStickBoost(BaseEstimator, RegressorMixin):
    """Broken-stick fit on the Sheffield delay first, then boosted trees on what it leaves."""

    def __init__(self, knots=(0, 200), seed=config.RANDOM_STATE, xgb_params=None):
        self.knots = knots
        self.seed = seed
        self.xgb_params = xgb_params

    def fit(self, x, y):
        self.stick_ = BrokenStickRegressor(self.knots).fit(x, y)
        self.boost_ = xgb_model(seed=self.seed, **(self.xgb_params or {})).fit(x, np.asarray(y) - self.stick_.predict(x))
        return self

    def predict(self, x):
        return self.stick_.predict(x) + self.boost_.predict(x)
