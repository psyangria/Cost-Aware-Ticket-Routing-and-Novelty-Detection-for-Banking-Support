"""Choose between automating, asking an agent, and flagging a ticket as unfamiliar."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import beta

from .economics import AUTOMATE, FLAG, REVIEW, Costs


def error_ceiling(wrong: int, n: int, confidence: float) -> float:
    """Highest true error rate still compatible with seeing `wrong` errors in n tickets (exact one-sided binomial bound)."""
    return 1.0 if n == 0 or wrong >= n else float(beta.ppf(confidence, wrong + 1, n - wrong))


def reliability_floor(score, right, cap: float, confidence: float, start: float = 0.40, step: float = 0.02) -> float:
    """Lowest reliability score at which tickets may be automated, so that their error rate stays under `cap`.

    Walks from the most reliable `start` share of validation tickets towards all of them and stops at the first share whose error
    ceiling exceeds the cap. The order is fixed beforehand and nothing after a failure is tried, so the walk as a whole
    keeps the stated confidence. Returns infinity (automate nothing) if even the first step fails.
    """
    score, right = np.asarray(score), np.asarray(right, dtype=bool)
    floor = np.inf
    for share in np.arange(start, 1 + step / 2, step):
        cut = np.quantile(score, 1 - min(share, 1.0))
        taken = score >= cut
        if error_ceiling(int((~right[taken]).sum()), int(taken.sum()), confidence) > cap:
            break
        floor = float(cut)
    return floor


@dataclass
class Policy:
    """Cheapest expected action, except that automation also needs a reliability score above `floor`.

    use_novelty=False treats every ticket as familiar, which removes the flag lane.
    """
    costs: Costs
    miss_if_new: float
    floor: float = -np.inf
    use_novelty: bool = True

    def decide(self, p, unfamiliar) -> tuple[np.ndarray, np.ndarray]:
        """(action, team) for each ticket."""
        u = np.asarray(unfamiliar) if self.use_novelty else np.zeros(len(p))
        cost = self.costs.expected(p, u, self.miss_if_new)
        cost[reliability(p, u) < self.floor, AUTOMATE] = np.inf
        if not self.use_novelty:
            cost[:, FLAG] = np.inf
        return cost.argmin(1), self.costs.best_team(p)


def reliability(p, unfamiliar) -> np.ndarray:
    """Probability that the ticket is familiar AND the likeliest team is right."""
    return (1 - np.asarray(unfamiliar)) * p.max(1)


def by_confidence(p, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """The usual rule of thumb: automate above a confidence threshold, review the rest."""
    return np.where(p.max(1) >= threshold, AUTOMATE, REVIEW), p.argmax(1)
