"""What each action costs, in expectation before the truth is known and in fact afterwards."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import load_config

AUTOMATE, REVIEW, FLAG = 0, 1, 2
ACTIONS = ["automate", "review", "flag"]
FAMILIAR, NEW_ISSUE, OFF_TOPIC = 0, 1, 2


@dataclass(frozen=True)
class Costs:
    """Dollars per ticket. wrong[i] is the cost of sending a ticket that belongs to team i anywhere else."""
    wrong: np.ndarray
    review: float
    specialist: float
    agent_accuracy: float
    agent_accuracy_unfamiliar: float
    specialist_accuracy: float
    unnoticed: float
    mix: tuple[float, float, float]

    @classmethod
    def load(cls, cfg: dict | None = None) -> "Costs":
        c = cfg or load_config("costs")
        teams = load_config("teams")["teams"]
        rework = c["rework_minutes"] / 60 * c["agent_hourly"]
        mix = tuple(c["mix"][k] for k in ("familiar", "new_issue", "off_topic"))
        if abs(sum(mix) - 1) > 1e-9:
            raise ValueError("the ticket mix must add up to 1")
        return cls(np.array([rework + c["harm"][t["harm"]] for t in teams.values()]), c["review_minutes"] / 60 * c["agent_hourly"],
                   c["investigate_minutes"] / 60 * c["specialist_hourly"], c["agent_accuracy"], c["agent_accuracy_unfamiliar"], c["specialist_accuracy"],
                   c["unnoticed_issue"], mix)

    def change(self, wrong_times: float = 1, people_times: float = 1, **fields) -> "Costs":
        """A copy with some assumptions changed."""
        return replace(self, wrong=self.wrong * wrong_times, review=self.review * people_times, specialist=self.specialist * people_times, **fields)

    def expected(self, p, unfamiliar, miss_if_new: float) -> np.ndarray:
        """Expected cost of [automating to the best team, review, flag] for each ticket.

        p            calibrated team probabilities, valid if the ticket is familiar
        unfamiliar   probability that it is not
        miss_if_new  how often the router is wrong on new issues, measured on validation intents
        """
        u, average = np.asarray(unfamiliar), self.wrong.mean()
        exposure = p @ self.wrong                            # expected loss if a familiar ticket is misrouted at random
        best = (exposure[:, None] - p * self.wrong).min(1)   # and if it goes to the team with the least expected loss
        automate = (1 - u) * best + u * (miss_if_new * average + self.unnoticed)
        review = self.review + (1 - u) * (1 - self.agent_accuracy) * exposure + u * ((1 - self.agent_accuracy_unfamiliar) * average + self.unnoticed)
        flag = self.specialist + (1 - self.specialist_accuracy) * ((1 - u) * exposure + u * average)
        return np.column_stack([automate, review, flag])

    def best_team(self, p) -> np.ndarray:
        """The team with the lowest expected loss. Differs from the likeliest team when a fraud ticket is plausible."""
        return ((p @ self.wrong)[:, None] - p * self.wrong).argmin(1)

    def realised(self, action, routed, truth, kind) -> np.ndarray:
        """Cost once the truth is known. People's mistakes enter as averages because no person handled these tickets.

        truth: the right team (ignored for off-topic tickets, which no team should get). kind: FAMILIAR, NEW_ISSUE or OFF_TOPIC."""
        action, routed, truth, kind = map(np.asarray, (action, routed, truth, kind))
        off, new = kind == OFF_TOPIC, kind == NEW_ISSUE
        loss = np.where(off, self.wrong.mean(), self.wrong[truth])
        automate = np.where((routed != truth) | off, loss, 0.0) + new * self.unnoticed
        agent = np.where(new, self.agent_accuracy_unfamiliar, self.agent_accuracy)
        review = self.review + np.where(off, 0, (1 - agent) * loss) + new * self.unnoticed
        flag = self.specialist + np.where(off, 0, (1 - self.specialist_accuracy) * loss)
        return np.choose(action, [automate, review, flag])

    def weights(self, kind) -> np.ndarray:
        """Weights that turn the test sample into the assumed real mix. They add up to 1."""
        kind = np.asarray(kind)
        n = np.bincount(kind, minlength=3)
        present = [self.mix[k] if n[k] else 0 for k in range(3)]
        return np.array([present[k] / max(n[k], 1) for k in range(3)])[kind] / sum(present)
