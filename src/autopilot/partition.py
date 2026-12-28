"""Near-duplicate groups and leakage-safe splits with held-out intents."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, vstack
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from .corpus import comparable, team_names


def near_duplicate_groups(texts, threshold: float, block: int = 1000) -> np.ndarray:
    """Group messages whose sets of 4-character pieces overlap by at least `threshold` (Jaccard), directly or through a chain."""
    x = CountVectorizer(analyzer="char_wb", ngram_range=(4, 4), binary=True, dtype=np.int32).fit_transform([comparable(t) for t in texts])
    size, pairs = np.asarray(x.sum(1)).ravel(), []
    for start in range(0, x.shape[0], block):
        shared = (x[start:start + block] @ x.T).tocoo()
        jaccard = shared.data / (size[shared.row + start] + size[shared.col] - shared.data)
        hit = jaccard >= threshold
        pairs.append(coo_matrix((np.ones(hit.sum(), dtype=np.int8), (shared.row[hit], shared.col[hit])), shape=shared.shape).tocsr())
    return connected_components(vstack(pairs), directed=False)[1]


@dataclass
class Split:
    """Row numbers into the ticket table. 'new' rows belong to intents that are absent from train."""
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    new_val: np.ndarray
    new_test: np.ndarray
    new_val_intents: list[str]
    new_test_intents: list[str]


def _quota(sizes: pd.Series, total: int) -> pd.Series:
    """Share `total` held-out intents across teams in proportion to team size (largest remainder)."""
    exact = sizes * total / sizes.sum()
    base = np.floor(exact).astype(int)
    base[(exact - base).sort_values(ascending=False, kind="stable").index[:total - base.sum()]] += 1
    return base


def make_splits(tickets: pd.DataFrame, cfg: dict) -> list[Split]:
    """One split per repeat. Test-only intents never overlap between repeats, so 60 of the 77 intents get a turn at being unseen."""
    rng, names = np.random.default_rng(cfg["seed"]), team_names()
    by_team = tickets.drop_duplicates("intent").groupby("team").intent.apply(sorted)
    order = {t: list(rng.permutation(v)) for t, v in by_team.items()}
    sizes = by_team.map(len)
    q_test, q_val = _quota(sizes, cfg["new_test_intents"]), _quota(sizes, cfg["new_val_intents"])
    intent, group, team = tickets.intent.to_numpy(), tickets.group.to_numpy(), tickets.team.to_numpy()
    splits = []
    for r in range(cfg["repeats"]):
        test_i, val_i = [], []
        for t in range(len(names)):
            a = r * q_test[t]
            chosen = order[t][a:a + q_test[t]]
            rest = [i for i in order[t] if i not in chosen]
            test_i += chosen
            val_i += list(rng.permutation(rest)[:q_val[t]])
        is_new_test, is_new_val = np.isin(intent, test_i), np.isin(intent, val_i)
        # A near-duplicate group may straddle intents. The stricter role wins and the rest of the group is dropped.
        near_test = np.isin(group, group[is_new_test])
        near_val = np.isin(group, group[is_new_val]) & ~near_test
        known = np.flatnonzero(~near_test & ~near_val)
        fold = np.empty(len(known), dtype=int)
        folds = StratifiedGroupKFold(cfg["folds"], shuffle=True, random_state=cfg["seed"] + r)
        for k, (_, rows) in enumerate(folds.split(known, team[known], group[known])):
            fold[rows] = k
        splits.append(Split(train=known[fold >= 2], val=known[fold == 1], test=known[fold == 0], new_val=np.flatnonzero(is_new_val & near_val),
                            new_test=np.flatnonzero(is_new_test), new_val_intents=sorted(val_i), new_test_intents=sorted(test_i)))
        assert_no_leakage(tickets, splits[-1])
    return splits


def assert_no_leakage(tickets: pd.DataFrame, s: Split) -> None:
    """Fail loudly if any message, near-duplicate group or held-out intent crosses a boundary it must not cross."""
    parts = {k: getattr(s, k) for k in ("train", "val", "test", "new_val", "new_test")}
    groups = {k: set(tickets.group.to_numpy()[v]) for k, v in parts.items()}
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if groups[a] & groups[b]:
                raise AssertionError(f"near-duplicate messages shared by {a} and {b}")
    familiar = set(tickets.intent.to_numpy()[np.concatenate([s.train, s.val, s.test])])
    if familiar & set(s.new_val_intents + s.new_test_intents) or set(s.new_val_intents) & set(s.new_test_intents):
        raise AssertionError("a held-out intent leaked")
    if set(tickets.team.to_numpy()[s.train]) != set(range(len(team_names()))):
        raise AssertionError("a team has no training tickets")
