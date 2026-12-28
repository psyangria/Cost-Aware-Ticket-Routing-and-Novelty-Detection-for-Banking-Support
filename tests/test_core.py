"""The maths, checked against hand calculations, brute force or simulation. No downloads needed."""
import numpy as np
import pandas as pd
import pytest

from autopilot import confidence, corpus, decision, economics, evaluation, load_config, novelty, partition
from autopilot.economics import AUTOMATE, FAMILIAR, FLAG, NEW_ISSUE, OFF_TOPIC, REVIEW, Costs
from autopilot.routers import Linear, Neighbours, Prototypes


@pytest.fixture(scope="module")
def clouds():
    """Three teams, each made of three separate clouds of points on a sphere."""
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(9, 12))
    cloud = np.repeat(np.arange(9), 60)
    x = centres[cloud] + rng.normal(scale=0.35, size=(540, 12))
    return x / np.linalg.norm(x, axis=1, keepdims=True), cloud % 3, cloud


# ---- text and splits
def test_comparable_ignores_case_punctuation_and_spacing():
    assert corpus.comparable("  I'm  LOST -- my card!! ") == corpus.comparable("im lost my card")
    assert corpus.clean("a\u00a0 b\n c ") == "a b c"


def test_near_duplicates_group_paraphrases_not_strangers():
    g = partition.near_duplicate_groups(["Why was my card payment declined?", "why was my card payment declined", "How do I change my address?"], 0.7)
    assert g[0] == g[1] != g[2]


def test_near_duplicate_groups_match_brute_force():
    texts = ["top up failed today", "top up failed", "my top up failed today", "close account", "please close my account", "close my account"]
    pieces = [{(" " + w + " ")[i:i + 4] for w in corpus.comparable(t).split() for i in range(max(1, len(w) - 1))} for t in texts]
    link = np.array([[len(a & b) / len(a | b) >= 0.5 for b in pieces] for a in pieces])
    reach = np.linalg.matrix_power(link.astype(int), 6) > 0
    g = partition.near_duplicate_groups(texts, 0.5)
    assert ((g[:, None] == g[None]) == reach).all()


def fake_tickets():
    table, names = corpus.team_table(), corpus.team_names()
    rows = [(f"{i} message {n}", i, names.index(t)) for i, t in zip(table.intent, table.team) for n in range(20)]
    d = pd.DataFrame(rows, columns=["text", "intent", "team"])
    d["group"] = np.random.default_rng(0).integers(0, len(d) // 2, len(d))      # random groups, so many straddle intents
    return d


def test_splits_keep_groups_and_held_out_intents_apart():
    d, cfg = fake_tickets(), load_config("experiment")["split"]
    splits = partition.make_splits(d, cfg)
    for s in splits:
        partition.assert_no_leakage(d, s)
        assert len(s.new_test_intents) == 12 and len(s.new_val_intents) == 8
    seen = [i for s in splits for i in s.new_test_intents]
    assert len(seen) == len(set(seen)) == 60


def test_the_leakage_check_actually_fires():
    d = fake_tickets()
    s = partition.make_splits(d, load_config("experiment")["split"])[0]
    s.test = np.r_[s.test, s.train[:1]]
    with pytest.raises(AssertionError):
        partition.assert_no_leakage(d, s)


def test_team_map_covers_each_intent_once():
    t = corpus.team_table()
    assert len(t) == t.intent.nunique() == 77 and set(t.team) == set(corpus.team_names())
    moved = corpus.team_table(swap_borderline=True)
    assert (t.team.to_numpy() != moved.team.to_numpy()).sum() == len(load_config("teams")["borderline"])


# ---- routers
@pytest.mark.parametrize("router", [Linear(10), Neighbours(5, 8), Prototypes(3)])
def test_routers_learn_and_return_probabilities(router, clouds):
    x, y, _ = clouds
    p = router.fit(x[::2], y[::2], 3).probabilities(x[1::2])
    assert np.allclose(p.sum(1), 1) and (p >= 0).all() and (p.argmax(1) == y[1::2]).mean() > 0.9


def test_more_prototypes_help_when_a_team_has_several_clouds(clouds):
    x, y, _ = clouds
    score = lambda k: (Prototypes(k).fit(x[::2], y[::2], 3).probabilities(x[1::2]).argmax(1) == y[1::2]).mean()
    assert score(3) > score(1) + 0.1


def test_neighbour_vote_by_hand():
    m = Neighbours(k=2, power=1).fit(np.eye(3), np.array([0, 1, 1]), 2)
    p = m.vote(np.array([[0, 1]]), np.array([[0.9, 0.3]]))
    assert np.allclose(p[0], [(2 * 0.75 + 1 / 3) / 3, (2 * 0.25 + 2 / 3) / 3])


# ---- confidence
def overconfident(n=8000):
    rng = np.random.default_rng(1)
    q = rng.dirichlet(np.ones(5), n)
    y = (q.cumsum(1) > rng.random((n, 1))).argmax(1)
    return confidence.normalise(q ** 2), y


@pytest.mark.parametrize("name", ["temperature", "isotonic"])
def test_calibration_repairs_an_overconfident_model_on_unseen_folds(name):
    p, y = overconfident()
    fixed = confidence.out_of_fold(name, p, y, np.arange(len(y)) % 4)
    assert confidence.calibration_error(fixed, y) < 0.3 * confidence.calibration_error(p, y)


def test_temperature_finds_the_right_power_and_keeps_the_answer():
    p, y = overconfident()
    t = confidence.Temperature().fit(p, y)
    assert t.power == pytest.approx(0.5, abs=0.05) and (t(p).argmax(1) == p.argmax(1)).all()


# ---- novelty
def test_detector_finds_points_from_an_unseen_cloud(clouds):
    x, y, cloud = clouds
    known = cloud != 8
    s = novelty.Signals().fit(x[known][::2], y[known][::2], 3, 3)
    a, b = s.geometry(x[known][1::2]), s.geometry(x[~known])
    assert all(novelty.auroc(a[:, i], b[:, i]) > 0.8 for i in range(2))


def test_mahalanobis_matches_the_direct_formula(clouds):
    x, y, _ = clouds
    s = novelty.Signals().fit(x, y, 3, 2)
    want = [min(np.sqrt((v - m) @ s.precision @ (v - m)) for m in s.means) for v in x[:10]]
    assert np.allclose(s.geometry(x[:10])[:, 2], want)


def test_detector_probabilities_follow_the_assumed_share_of_new_tickets():
    rng = np.random.default_rng(0)
    d = novelty.Detector([0]).fit(rng.normal(0, 1, (4000, 1)), rng.normal(2, 1, (1000, 1)))
    traffic = np.r_[rng.normal(0, 1, (9000, 1)), rng.normal(2, 1, (1000, 1))]
    assert d.probability(traffic, 0.10).mean() == pytest.approx(0.10, abs=0.01)


# ---- costs and decisions
def simple(**k):
    base = dict(wrong=np.array([4.0, 10.0, 30.0]), review=1.0, specialist=3.0, agent_accuracy=0.95, agent_accuracy_unfamiliar=0.8, specialist_accuracy=0.98, unnoticed=5.0, mix=(0.9, 0.07, 0.03))
    return Costs(**(base | k))


def test_expected_costs_by_hand():
    c = simple()
    a, r, f = c.expected(np.array([[0.7, 0.2, 0.1]]), [0.0], 0.4)[0]
    assert (a, r, f) == pytest.approx((min(0.2 * 10 + 0.1 * 30, 0.7 * 4 + 0.1 * 30, 0.7 * 4 + 0.2 * 10), 1 + 0.05 * 7.8, 3 + 0.02 * 7.8))
    a, r, f = c.expected(np.array([[0.7, 0.2, 0.1]]), [1.0], 0.4)[0]
    m = 44 / 3
    assert (a, r, f) == pytest.approx((0.4 * m + 5, 1 + 0.2 * m + 5, 3 + 0.02 * m))


def test_expected_cost_equals_average_realised_cost():
    """If the probabilities are right, the average bill matches the forecast. Checked for every action."""
    c, rng, n = simple(), np.random.default_rng(0), 200_000
    p = np.tile([0.6, 0.3, 0.1], (n, 1))
    truth = rng.choice(3, n, p=[0.6, 0.3, 0.1])
    for action in (AUTOMATE, REVIEW, FLAG):
        got = c.realised(np.full(n, action), c.best_team(p), truth, np.full(n, FAMILIAR)).mean()
        assert got == pytest.approx(c.expected(p[:1], [0.0], 0.4)[0, action], rel=0.02)


def test_the_three_lanes_open_when_they_should():
    policy = decision.Policy(simple(), miss_if_new=0.4)
    p = np.array([[0.98, 0.01, 0.01], [0.4, 0.3, 0.3], [0.98, 0.01, 0.01]])
    assert policy.decide(p, np.array([0.01, 0.01, 0.95]))[0].tolist() == [AUTOMATE, REVIEW, FLAG]


def test_the_policy_never_picks_a_dearer_action():
    rng, c = np.random.default_rng(0), simple()
    p, u = rng.dirichlet(np.full(3, 0.3), 500), rng.random(500)
    action, _ = decision.Policy(c, 0.4).decide(p, u)
    cost = c.expected(p, u, 0.4)
    assert np.allclose(cost[np.arange(500), action], cost.min(1))


def test_without_novelty_nothing_is_flagged_and_the_floor_blocks_automation():
    p, u = np.array([[0.99, 0.005, 0.005]]), np.array([0.9])
    assert decision.Policy(simple(), 0.4, use_novelty=False).decide(p, u)[0][0] == AUTOMATE
    assert decision.Policy(simple(), 0.4, floor=0.995, use_novelty=False).decide(p, u)[0][0] == REVIEW


def test_realised_costs_by_hand():
    c, m = simple(), 44 / 3
    got = c.realised([AUTOMATE, AUTOMATE, AUTOMATE, REVIEW, FLAG, AUTOMATE], [2, 0, 1, 0, 0, 0], [2, 2, 1, 2, 2, -1], [FAMILIAR, FAMILIAR, NEW_ISSUE, NEW_ISSUE, NEW_ISSUE, OFF_TOPIC])
    assert np.allclose(got, [0, 30, 5, 1 + 0.2 * 30 + 5, 3 + 0.02 * 30, m])


def test_weights_reproduce_the_assumed_mix():
    c, kind = simple(), np.r_[np.zeros(100, int), np.ones(400, int), np.full(50, 2)]
    w = c.weights(kind)
    assert [w[kind == k].sum() for k in range(3)] == pytest.approx([0.9, 0.07, 0.03])


def test_error_ceiling_known_values():
    assert decision.error_ceiling(0, 100, 0.95) == pytest.approx(1 - 0.05 ** 0.01)
    assert decision.error_ceiling(0, 0, 0.95) == 1


def test_the_cap_holds_in_repeated_experiments():
    """Known truth: P(right | score) = score. The true error of the automated tickets may exceed the cap in about 5% of worlds."""
    rng, broken, worlds = np.random.default_rng(0), 0, 400
    draw = lambda n: 1 - 0.25 * rng.random(n) ** 3
    grid = draw(400_000)
    for _ in range(worlds):
        s = draw(1800)
        floor = decision.reliability_floor(s, rng.random(1800) < s, cap=0.03, confidence=0.95)
        taken = grid[grid >= floor]
        broken += len(taken) > 0 and (1 - taken).mean() > 0.03
    assert broken / worlds < 0.08


def test_a_bad_model_is_not_allowed_to_automate():
    rng = np.random.default_rng(0)
    assert decision.reliability_floor(rng.random(1000), rng.random(1000) < 0.8, 0.02, 0.95) == np.inf


# ---- evaluation
def test_risk_coverage_by_hand():
    c, r = evaluation.risk_coverage([0.9, 0.2, 0.6], [True, False, True])
    assert np.allclose(c, [1 / 3, 2 / 3, 1]) and np.allclose(r, [0, 0, 1 / 3])


def test_cluster_bootstrap_is_wider_when_rows_repeat():
    v = np.random.default_rng(0).normal(size=200)
    lone, copied = evaluation.cluster_bootstrap(v, np.arange(200)), evaluation.cluster_bootstrap(np.repeat(v, 5), np.repeat(np.arange(200), 5))
    naive = evaluation.cluster_bootstrap(np.repeat(v, 5), np.arange(1000))
    assert copied[2] - copied[1] == pytest.approx(lone[2] - lone[1], rel=0.05) and naive[2] - naive[1] < 0.6 * (lone[2] - lone[1])


def test_strata_are_mixed_with_the_given_shares():
    v, k = np.r_[np.zeros(50), np.ones(10)], np.r_[np.zeros(50, int), np.ones(10, int)]
    assert evaluation.cluster_bootstrap(v, np.arange(60), stratum=k, share=[0.9, 0.1])[0] == pytest.approx(0.1)
