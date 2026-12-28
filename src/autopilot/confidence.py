"""Make a router's probabilities honest: of the tickets given 90%, about 90% should be right."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

FLOOR = 1e-6


def normalise(p):
    p = np.maximum(p, FLOOR)
    return p / p.sum(1, keepdims=True)


class AsIs:
    def fit(self, p, y):
        return self

    def __call__(self, p):
        return normalise(p)


class Temperature:
    """Raise every probability to one shared power, chosen to make the true teams most likely. Never changes the predicted team."""

    def fit(self, p, y):
        logs = np.log(normalise(p))
        self.power = float(np.exp(minimize_scalar(lambda a: negative_log_likelihood(self._apply(logs, np.exp(a)), y), bounds=(-4, 4), method="bounded").x))
        return self

    @staticmethod
    def _apply(logs, power):
        z = logs * power
        return normalise(np.exp(z - z.max(1, keepdims=True)))

    def __call__(self, p):
        return self._apply(np.log(normalise(p)), self.power)


class Isotonic:
    """A free-form rising curve per team. More flexible than Temperature, and easier to overfit."""

    def fit(self, p, y):
        self.curves = [IsotonicRegression(out_of_bounds="clip").fit(p[:, t], y == t) for t in range(p.shape[1])]
        return self

    def __call__(self, p):
        return normalise(np.column_stack([c.predict(p[:, t]) for t, c in enumerate(self.curves)]))


CALIBRATORS = {"none": AsIs, "temperature": Temperature, "isotonic": Isotonic}


def negative_log_likelihood(p, y) -> float:
    return float(-np.log(np.maximum(p[np.arange(len(y)), y], FLOOR)).mean())


def brier(p, y) -> float:
    return float(((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean())


def calibration_bins(p, y, bins: int = 10) -> np.ndarray:
    """Equal-sized bins by confidence: columns are mean confidence, accuracy, count."""
    top, right = p.max(1), p.argmax(1) == y
    return np.array([(top[b].mean(), right[b].mean(), len(b)) for b in np.array_split(np.argsort(top, kind="stable"), bins) if len(b)])


def calibration_error(p, y, bins: int = 10) -> float:
    """Average gap between confidence and accuracy (expected calibration error)."""
    b = calibration_bins(p, y, bins)
    return float((b[:, 2] * abs(b[:, 0] - b[:, 1])).sum() / b[:, 2].sum())


def out_of_fold(name: str, p, y, folds) -> np.ndarray:
    """Calibrate each fold with a calibrator fitted on the others, so its quality is judged on rows it has not seen."""
    out = np.empty_like(p, dtype=float)
    for f in np.unique(folds):
        out[folds == f] = CALIBRATORS[name]().fit(p[folds != f], y[folds != f])(p[folds == f])
    return out
