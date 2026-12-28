"""Metrics and their uncertainty."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support


def classification(y, predicted, teams: int) -> dict:
    p, r, _, n = precision_recall_fscore_support(y, predicted, labels=range(teams), zero_division=0)
    return {"accuracy": float((y == predicted).mean()), "macro_f1": float(f1_score(y, predicted, average="macro", labels=range(teams), zero_division=0)),
            "precision": p.tolist(), "recall": r.tolist(), "tickets": n.tolist(), "confusion": confusion_matrix(y, predicted, labels=range(teams)).tolist()}


def risk_coverage(score, right) -> tuple[np.ndarray, np.ndarray]:
    """(share automated, error rate among them) when tickets are automated from the highest score down."""
    right = np.asarray(right, bool)[np.argsort(-np.asarray(score), kind="stable")]
    n = np.arange(1, len(right) + 1)
    return n / len(right), np.cumsum(~right) / n


def cluster_bootstrap(value, cluster, stratum=None, share=None, draws: int = 2000, level: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high) resampling whole clusters.

    Rows that share a cluster (the same message in several repeats, near-duplicates, one intent) are not independent
    evidence, so they enter or leave together. For a paired comparison, pass the row-wise difference.
    stratum and share: average each stratum separately, then combine the averages with fixed shares (the assumed ticket mix).
    """
    value, cluster = np.asarray(value, float), np.asarray(cluster)
    stratum = np.zeros(len(value), int) if stratum is None else np.asarray(stratum)
    share = [1.0] if share is None else share
    rng, centre, sims = np.random.default_rng(seed), 0.0, np.zeros(draws)
    for k, w in enumerate(share):
        rows = stratum == k
        if not w:
            continue
        _, code = np.unique(cluster[rows], return_inverse=True)
        top, size = np.bincount(code, value[rows]), np.bincount(code)
        times = rng.multinomial(len(top), np.full(len(top), 1 / len(top)), draws)
        centre += w * top.sum() / size.sum()
        sims += w * (times @ top) / (times @ size)
    tail = (1 - level) / 2
    return float(centre), float(np.quantile(sims, tail)), float(np.quantile(sims, 1 - tail))
