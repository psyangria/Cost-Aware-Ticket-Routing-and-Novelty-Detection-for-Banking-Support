"""Does this ticket look like anything in the training data?

Four signals, all higher for stranger tickets:
  uncertainty   1 - calibrated confidence of the router
  neighbours    1 - mean cosine to the 5 closest past tickets
  prototypes    1 - cosine to the closest cluster centre
  mahalanobis   distance to the closest team centre, scaled by how the training tickets spread
"""
from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .routers import Neighbours, Prototypes

SIGNALS = ["uncertainty", "neighbours", "prototypes", "mahalanobis"]


class Signals:
    """Fitted on training tickets only."""

    def fit(self, x, y, teams: int, per_team: int):
        self.near = Neighbours(k=5).fit(x, y, teams)
        self.proto = Prototypes(per_team).fit(x, y, teams)
        self.means = np.vstack([x[y == t].mean(0) if (y == t).any() else x.mean(0) for t in range(teams)])
        self.precision = LedoitWolf().fit(x - self.means[y]).precision_
        return self

    def geometry(self, x) -> np.ndarray:
        """The three signals that depend only on the message vector, not on the router."""
        px, pm = x @ self.precision, self.means @ self.precision
        squared = (px * x).sum(1)[:, None] - 2 * px @ self.means.T + (pm * self.means).sum(1)
        return np.column_stack([1 - self.near.closest(x)[1].mean(1), 1 - self.proto.similarity(x).max(1), np.sqrt(np.maximum(squared.min(1), 0))])


def with_uncertainty(p, geometry) -> np.ndarray:
    """All signals, one column each. p: calibrated router probabilities."""
    return np.column_stack([1 - p.max(1), geometry])


class Detector:
    """Probability that a ticket is unfamiliar, from one or more signals.

    Learned from validation tickets of held-out intents. Those are far more common there than in real traffic,
    so the learned odds are corrected to the assumed real share (`prior`).
    """

    def __init__(self, columns: list[int]):
        self.columns = columns

    def fit(self, familiar, new):
        z = np.vstack([familiar, new])[:, self.columns]
        self.scale = StandardScaler().fit(z)
        self.model = LogisticRegression(C=1.0, class_weight="balanced").fit(self.scale.transform(z), np.r_[np.zeros(len(familiar)), np.ones(len(new))])
        return self

    def score(self, s) -> np.ndarray:
        """Log-odds of being unfamiliar if half of all tickets were."""
        return self.model.decision_function(self.scale.transform(s[:, self.columns]))

    def probability(self, s, prior: float) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.score(s) + np.log(prior / (1 - prior)))))


def auroc(familiar, new) -> float:
    """Chance that a random new ticket scores as stranger than a random familiar one. 0.5 is guessing."""
    return float(roc_auc_score(np.r_[np.zeros(len(familiar)), np.ones(len(new))], np.r_[familiar, new]))


def caught_at(familiar, new, false_flags: float = 0.05, reference=None) -> float:
    """Share of new tickets above the score that only `false_flags` of the reference (default: these familiar) tickets exceed."""
    return float((new > np.quantile(familiar if reference is None else reference, 1 - false_flags)).mean())


def cross_validated_scores(columns, familiar, familiar_groups, new, new_intents, folds: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Scores for validation tickets from detectors that saw neither their near-duplicates nor their intent."""
    def assign(keys):
        unique = np.unique(keys)
        return np.random.default_rng(0).permutation(len(unique))[np.searchsorted(unique, keys)] % folds
    a, b = assign(familiar_groups), assign(new_intents)
    out_a, out_b = np.empty(len(familiar)), np.empty(len(new))
    for f in range(folds):
        d = Detector(columns).fit(familiar[a != f], new[b != f])
        out_a[a == f], out_b[b == f] = d.score(familiar[a == f]), d.score(new[b == f])
    return out_a, out_b
