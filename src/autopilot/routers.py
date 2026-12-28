"""Classifiers. Each takes unit-length rows and team numbers, and returns one probability per team.

Three ideas about what a team looks like in feature space:
  Linear      one direction per team
  Neighbours  no shape at all: ask the most similar past tickets
  Prototypes  several centres per team, found by clustering
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression


def dense(x) -> np.ndarray:
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


class Majority:
    """Baseline: always the biggest team, with the training shares as probabilities."""

    def fit(self, x, y, teams: int):
        self.share = np.bincount(y, minlength=teams) / len(y)
        return self

    def probabilities(self, x) -> np.ndarray:
        return np.tile(self.share, (x.shape[0], 1))


class Linear:
    """Multinomial logistic regression."""

    def __init__(self, C: float = 10):
        self.C = C

    def fit(self, x, y, teams: int):
        self.model, self.teams = LogisticRegression(C=self.C, max_iter=2000).fit(x, y), teams
        return self

    def probabilities(self, x) -> np.ndarray:
        out = np.zeros((x.shape[0], self.teams))
        out[:, self.model.classes_] = self.model.predict_proba(x)
        return out


class Neighbours:
    """Weighted vote of the k most similar past tickets. A vote counts similarity ** power, so a high power trusts the closest ones."""

    def __init__(self, k: int = 10, power: float = 8):
        self.k, self.power = k, power

    def fit(self, x, y, teams: int):
        self.x, self.y, self.teams = x, np.asarray(y), teams
        self.share = np.bincount(y, minlength=teams) / len(y)
        return self

    def closest(self, x, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(row numbers in the training set, cosine similarities) of the k closest past tickets, best first."""
        k, rows, sims = k or self.k, [], []
        for i in range(0, x.shape[0], 512):
            s = dense(x[i:i + 512] @ self.x.T)
            best = np.argsort(-s, axis=1, kind="stable")[:, :k]
            rows.append(best)
            sims.append(np.take_along_axis(s, best, axis=1))
        return np.vstack(rows), np.clip(np.vstack(sims), 0, 1)

    def probabilities(self, x) -> np.ndarray:
        return self.vote(*self.closest(x))

    def vote(self, rows, sims) -> np.ndarray:
        weight = sims ** self.power + 1e-12
        votes = np.zeros((len(rows), self.teams))
        np.add.at(votes, (np.arange(len(rows))[:, None], self.y[rows]), weight / weight.sum(1, keepdims=True))
        return (self.k * votes + self.share) / (self.k + 1)  # one extra vote spread by team size: no probability is ever exactly 0 or 1


class Prototypes:
    """k-means inside each team, then a softmax over the similarity to each team's closest centre."""

    def __init__(self, per_team: int = 10, sharpness: float = 20, seed: int = 0):
        self.per_team, self.sharpness, self.seed = per_team, sharpness, seed

    def fit(self, x, y, teams: int):
        centres, self.owner, self.teams = [], [], teams
        for t in range(teams):
            rows = np.flatnonzero(y == t)
            if not len(rows):              # a team nobody has written to yet: a zero vector is similar to nothing
                centres.append(np.zeros((1, x.shape[1])))
                self.owner.append(t)
                continue
            k = min(self.per_team, len(rows))
            c = KMeans(k, n_init=2, random_state=self.seed).fit(x[rows]).cluster_centers_
            centres.append(c / np.linalg.norm(c, axis=1, keepdims=True))
            self.owner += [t] * k
        self.centres, self.owner = np.vstack(centres), np.array(self.owner)
        return self

    def similarity(self, x) -> np.ndarray:
        """Cosine to the closest centre of each team."""
        s = np.asarray(x @ self.centres.T)
        return np.column_stack([s[:, self.owner == t].max(1) for t in range(self.teams)])

    def probabilities(self, x) -> np.ndarray:
        z = self.sharpness * self.similarity(x)
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)


ROUTERS = {"linear": Linear, "neighbours": Neighbours, "prototypes": Prototypes}
