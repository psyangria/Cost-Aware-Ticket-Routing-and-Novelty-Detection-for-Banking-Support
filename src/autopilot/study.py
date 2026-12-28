"""The experiment, in two steps that must run in this order.

develop()  tunes and compares everything on training and validation tickets, then writes reports/data/frozen.json
final()    reads frozen.json and scores the test tickets. It chooses nothing.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score
from sklearn.model_selection import StratifiedGroupKFold

from . import ROOT, confidence, corpus, load_config, novelty, partition
from .confidence import CALIBRATORS
from .decision import Policy, by_confidence, error_ceiling, reliability, reliability_floor
from .economics import AUTOMATE, FAMILIAR, FLAG, NEW_ISSUE, OFF_TOPIC, REVIEW, Costs
from .evaluation import classification, cluster_bootstrap, risk_coverage
from .features import Encoder, tfidf
from .routers import ROUTERS, Majority

log = logging.getLogger("autopilot")
REPORTS = ROOT / "reports"
SAVED = REPORTS / "data"
CFG = load_config("experiment")
TEAMS = len(corpus.team_names())
CANDIDATES = [(f, r) for f in ("tfidf", "minilm") for r in ROUTERS]
SIGNAL_SETS = {**{s: [i] for i, s in enumerate(novelty.SIGNALS)}, "uncertainty + neighbours": [0, 1], "all four": [0, 1, 2, 3]}


def save(name: str, content) -> None:
    SAVED.mkdir(parents=True, exist_ok=True)
    (SAVED / f"{name}.json").write_text(json.dumps(content, indent=1, default=lambda o: o.tolist()) + "\n")


def load(name: str):
    path = SAVED / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `python -m autopilot develop`, then `python -m autopilot final`.")
    return json.loads(path.read_text())


@dataclass
class Data:
    tickets: pd.DataFrame
    vectors: np.ndarray          # MiniLM, one row per ticket
    off_topic: pd.DataFrame
    off_vectors: np.ndarray
    splits: list
    audit: dict


def prepare() -> Data:
    tickets, audit = corpus.load_tickets()
    tickets["group"] = partition.near_duplicate_groups(tickets.text, CFG["split"]["near_duplicate_jaccard"])
    off, encoder = corpus.load_off_topic(), Encoder()
    size = tickets.group.value_counts()
    published = tickets.source == "test"
    audit |= {"near_duplicate_groups": int((size > 1).sum()), "messages_in_groups": int(size[size > 1].sum()), "largest_group": int(size.max()),
              "published_test_messages_grouped_with_published_train": float(tickets.group[published].isin(set(tickets.group[~published])).mean())}
    return Data(tickets, encoder.encode_cached("tickets", tickets.text), off, encoder.encode_cached("off-topic", off.text), partition.make_splits(tickets, CFG["split"]), audit)


def matrices(data: Data, s, kind: str, tfidf_kind: str, texts=None) -> dict:
    """Feature rows for every part of one split. TF-IDF is fitted on the training part only."""
    parts = ("train", "val", "test", "new_val", "new_test")
    if kind == "minilm":
        return {**{k: data.vectors[getattr(s, k)] for k in parts}, "off": data.off_vectors}
    text = data.tickets.text.to_numpy() if texts is None else texts
    v = tfidf(tfidf_kind)
    out = {"train": v.fit_transform(text[s.train])}
    return {**out, **{k: v.transform(text[getattr(s, k)]) for k in parts[1:]}, "off": v.transform(data.off_topic.text)}


# ---------------------------------------------------------------- tuning, inside the training part only

def options(router: str) -> list[dict]:
    g = CFG["search"][router]
    keys = list(g)
    return [dict(zip(keys, v)) for v in (np.array(np.meshgrid(*g.values(), indexing="ij")).reshape(len(keys), -1).T.tolist())]


def typed(cfg: dict) -> dict:
    return {k: int(v) if k in ("k", "per_team") else v for k, v in cfg.items()}


def neighbour_grid(feats, folds, y) -> list[dict]:
    """Every neighbour setting from one search per fold: the similarities do not depend on k or power."""
    total = {i: 0.0 for i in range(len(options("neighbours")))}
    for (a, b), (xa, xb) in zip(folds, feats):
        model = ROUTERS["neighbours"]().fit(xa, y[a], TEAMS)
        rows, sims = model.closest(xb, max(CFG["search"]["neighbours"]["k"]))
        for i, c in enumerate(map(typed, options("neighbours"))):
            model.k, model.power = c["k"], c["power"]
            total[i] += f1_score(y[b], model.vote(rows[:, :c["k"]], sims[:, :c["k"]]).argmax(1), average="macro") / len(folds)
    return [{**typed(c), "macro_f1": total[i]} for i, c in enumerate(options("neighbours"))]


def tune(data: Data, s) -> dict:
    """Grouped 4-fold cross-validation on the training tickets. Returns the best settings and the whole grid, by macro-F1."""
    y, group = data.tickets.team.to_numpy()[s.train], data.tickets.group.to_numpy()[s.train]
    text, vec = data.tickets.text.to_numpy()[s.train], data.vectors[s.train]
    folds = list(StratifiedGroupKFold(CFG["search"]["cv_folds"], shuffle=True, random_state=0).split(text, y, group))

    def score(feats, router, cfg):
        return float(np.mean([f1_score(y[b], ROUTERS[router](**cfg).fit(xa, y[a], TEAMS).probabilities(xb).argmax(1), average="macro") for (a, b), (xa, xb) in zip(folds, feats)]))

    by_kind = {}
    for kind in CFG["search"]["tfidf"]:
        feats = []
        for a, b in folds:
            v = tfidf(kind)
            feats.append((v.fit_transform(text[a]), v.transform(text[b])))
        by_kind[kind] = (score(feats, "linear", {"C": 10}), feats)
    kind = max(by_kind, key=lambda k: by_kind[k][0])
    grids, best = {"tfidf kind": [{"kind": k, "macro_f1": v[0]} for k, v in by_kind.items()]}, {"tfidf_kind": kind}
    for name, feats in (("tfidf", by_kind[kind][1]), ("minilm", [(vec[a], vec[b]) for a, b in folds])):
        for router in ROUTERS:
            grid = neighbour_grid(feats, folds, y) if router == "neighbours" else [{**typed(c), "macro_f1": score(feats, router, typed(c))} for c in options(router)]
            grids[f"{name}/{router}"] = grid
            best[f"{name}/{router}"] = {k: v for k, v in max(grid, key=lambda g: g["macro_f1"]).items() if k != "macro_f1"}
    return {"best": best, "grids": grids}


# ---------------------------------------------------------------- one fitted system on one split

class System:
    """Router, calibrator, unfamiliarity detector and policy, fitted on train + validation of one split."""

    def __init__(self, data: Data, s, settings: dict, features: str, router: str, calibrator: str, signals: str, y=None, x=None, shape=None, costs=None):
        t = data.tickets
        self.y = t.team.to_numpy() if y is None else y
        self.s, self.costs, self.signals = s, costs or Costs.load(), SIGNAL_SETS[signals]
        x = x or matrices(data, s, features, settings["tfidf_kind"])
        emb = matrices(data, s, "minilm", "")
        self.router = ROUTERS[router](**settings[f"{features}/{router}"]).fit(x["train"], self.y[s.train], TEAMS)
        self.raw = {k: self.router.probabilities(x[k]) for k in ("val", "test", "new_val", "new_test", "off")}
        group, yv = t.group.to_numpy()[s.val], self.y[s.val]
        half = np.random.default_rng(0).permutation(group.max() + 1)[group] % 5     # near-duplicates stay together here too
        self.calibrate = CALIBRATORS[calibrator]().fit(self.raw["val"], yv)
        self.p = {k: self.calibrate(v) for k, v in self.raw.items()}
        self.p_val = confidence.out_of_fold(calibrator, self.raw["val"], yv, half)     # honest validation probabilities
        self.signal_model = None
        if shape is None:
            self.signal_model = model = novelty.Signals().fit(emb["train"], self.y[s.train], TEAMS, settings["minilm/prototypes"]["per_team"])
            shape = {k: model.geometry(emb[k]) for k in self.p}
        self.shape = shape
        self.sig = {k: novelty.with_uncertainty(self.p_val if k == "val" else self.p[k], shape[k]) for k in self.p}
        self.detector = novelty.Detector(self.signals).fit(self.sig["val"], self.sig["new_val"])
        self.cv_familiar, self.cv_new = novelty.cross_validated_scores(self.signals, self.sig["val"], group, self.sig["new_val"], t.intent.to_numpy()[s.new_val])
        self.set_costs(self.costs)

    def set_costs(self, costs: Costs) -> None:
        """(Re)derive the policy. Uses validation tickets only."""
        self.costs = costs
        self.prior = costs.mix[NEW_ISSUE] + costs.mix[OFF_TOPIC]
        self.u = {k: self.detector.probability(v, self.prior) for k, v in self.sig.items()}
        shift = np.log(self.prior / (1 - self.prior))
        self.u_val, self.u_new_val = (1 / (1 + np.exp(-(z + shift))) for z in (self.cv_familiar, self.cv_new))
        self.miss = float((costs.best_team(self.p["new_val"]) != self.y[self.s.new_val]).mean())
        c = CFG["policy"]
        right = costs.best_team(self.p_val) == self.y[self.s.val]
        self.floor = reliability_floor(reliability(self.p_val, self.u_val), right, c["error_cap"], c["confidence"], c["start_share"])
        self.floor_simple = reliability_floor(self.p_val.max(1), right, c["error_cap"], c["confidence"], c["start_share"])

    def explain(self, x) -> dict:
        """Everything behind the decision for one message vector. Needs a MiniLM router and its own signal model."""
        p = self.calibrate(self.router.probabilities(x))
        signals = novelty.with_uncertainty(p, self.signal_model.geometry(x))
        u = self.detector.probability(signals, self.prior)
        action, team = Policy(self.costs, self.miss, self.floor).decide(p, u)
        rows, sims = self.signal_model.near.closest(x)
        return {"probabilities": p[0], "unfamiliar": float(u[0]), "signals": signals[0], "action": int(action[0]), "team": int(team[0]), "expected": self.costs.expected(p, u, self.miss)[0],
                "reliability": float(reliability(p, u)[0]), "similar": self.s.train[rows[0]], "similarity": sims[0]}

    def policies(self, p, u) -> dict:
        """(action, team) of every policy that is compared. Thresholds come from validation."""
        n = len(p)
        return {"all to agents": (np.full(n, REVIEW), self.costs.best_team(p)), "automate all": (np.full(n, AUTOMATE), p.argmax(1)),
                "confidence >= 0.90": by_confidence(p, 0.90), "confidence, 2% cap": by_confidence(p, self.floor_simple),
                "cost rule, no novelty": Policy(self.costs, self.miss, use_novelty=False).decide(p, u),
                "three-way, no cap": Policy(self.costs, self.miss).decide(p, u), "three-way": Policy(self.costs, self.miss, self.floor).decide(p, u)}


def policy_summary(costs: Costs, action, team, truth, kind) -> dict:
    """What a policy did to familiar, new-issue and off-topic tickets, and what it cost per 1,000 tickets of the assumed mix."""
    out = {"cost_per_1000": float(1000 * (costs.weights(kind) @ costs.realised(action, team, truth, kind)))}
    for k, name in ((FAMILIAR, "familiar"), (NEW_ISSUE, "new_issue"), (OFF_TOPIC, "off_topic")):
        m = kind == k
        if m.any():
            auto = m & (action == AUTOMATE)
            wrong = np.ones(auto.sum(), bool) if k == OFF_TOPIC else team[auto] != truth[auto]
            out[name] = {"automated": float(auto.sum() / m.sum()), "review": float((action[m] == REVIEW).mean()), "flagged": float((action[m] == FLAG).mean()),
                         "error_among_automated": float(wrong.mean()) if auto.any() else 0.0}
    return out


# ---------------------------------------------------------------- development

def check_mapping(data: Data) -> tuple[dict, np.ndarray]:
    """Does the hand-made team map agree with how the messages themselves cluster? Also returns the cluster-made map."""
    t = data.tickets
    intents = sorted(t.intent.unique())
    centre = np.vstack([data.vectors[(t.intent == i).to_numpy()].mean(0) for i in intents])
    centre /= np.linalg.norm(centre, axis=1, keepdims=True)
    mine = t.drop_duplicates("intent").set_index("intent").team[intents].to_numpy()
    auto = AgglomerativeClustering(TEAMS, metric="cosine", linkage="average").fit_predict(centre)
    ward = AgglomerativeClustering(TEAMS).fit_predict(centre)
    sim = centre @ centre.T - 2 * np.eye(len(intents))
    nearest = sim.argmax(1)
    rng = np.random.default_rng(0)
    chance = np.mean([np.mean(q == q[nearest]) for q in (rng.permutation(mine) for _ in range(500))])
    odd = [{"intent": intents[i], "team": corpus.team_names()[mine[i]], "closest_intent": intents[nearest[i]], "its_team": corpus.team_names()[mine[nearest[i]]]} for i in np.flatnonzero(mine != mine[nearest])]
    result = {"closest_intent_has_same_team": float((mine == mine[nearest]).mean()), "expected_by_chance": float(chance), "closest_intent_differs": odd,
              "clustering": {n: {"adjusted_rand": float(adjusted_rand_score(mine, c)), "nmi": float(normalized_mutual_info_score(mine, c)), "sizes": np.bincount(c).tolist()} for n, c in (("ward", ward), ("average", auto))}}
    return result, t.intent.map(dict(zip(intents, ward))).to_numpy()


def develop() -> None:
    data, start = prepare(), time.time()
    mapping, _ = check_mapping(data)
    text_plain = np.array([corpus.comparable(t) for t in data.tickets.text], dtype=object)
    plain_vectors = Encoder().encode_cached("tickets-plain", text_plain)
    repeats = []
    for r, s in enumerate(data.splits):
        tuned = tune(data, s)
        best, y = tuned["best"], data.tickets.team.to_numpy()
        out = {"tuning": tuned, "sizes": {k: len(getattr(s, k)) for k in ("train", "val", "test", "new_val", "new_test")}, "routers": {}, "detectors": {}, "policies": {}}
        X = {f: matrices(data, s, f, best["tfidf_kind"]) for f in ("tfidf", "minilm")}
        out["routers"]["majority"] = classification(y[s.val], Majority().fit(X["minilm"]["train"], y[s.train], TEAMS).probabilities(X["minilm"]["val"]).argmax(1), TEAMS)
        shared = None
        for f, k in CANDIDATES:
            runs = {c: System(data, s, best, f, k, c, "all four", x=X[f], shape=shared) for c in CALIBRATORS}
            shared = runs["none"].shape
            row = classification(y[s.val], runs["none"].p["val"].argmax(1), TEAMS)
            row["calibration"] = {c: {"log_loss": confidence.negative_log_likelihood(v.p_val, y[s.val]), "ece": confidence.calibration_error(v.p_val, y[s.val])} for c, v in runs.items()}
            row["policy"] = {}
            for c, v in runs.items():
                act, team = v.policies(v.p_val, v.u_val)["three-way"]
                row["policy"][c] = policy_summary(v.costs, act, team, y[s.val], np.zeros(len(act), int))["familiar"]["automated"]
            out["routers"][f"{f}/{k}"] = row
            groups, intents = data.tickets.group.to_numpy()[s.val], data.tickets.intent.to_numpy()[s.new_val]
            v = runs["temperature"]
            out["detectors"][f"{f}/{k}"] = {n: (lambda a, b: {"auroc": novelty.auroc(a, b), "caught_at_5pct": novelty.caught_at(a, b)})(*novelty.cross_validated_scores(cols, v.sig["val"], groups, v.sig["new_val"], intents)) for n, cols in SIGNAL_SETS.items()}
            truth, kind = np.r_[y[s.val], y[s.new_val]], np.r_[np.zeros(len(s.val), int), np.ones(len(s.new_val), int)]
            acts = v.policies(np.vstack([v.p_val, v.p["new_val"]]), np.r_[v.u_val, v.u_new_val])
            out["policies"][f"{f}/{k}"] = {n: policy_summary(v.costs, a, t, truth, kind) for n, (a, t) in acts.items()}
        # Ablations that need refitting
        cfg = {k: best[f"minilm/{k}"] for k in ROUTERS}
        out["plain_text"] = {k: float((ROUTERS[k](**cfg[k]).fit(plain_vectors[s.train], y[s.train], TEAMS).probabilities(plain_vectors[s.val]).argmax(1) == y[s.val]).mean()) for k in ROUTERS}
        order = np.random.default_rng(r).permutation(s.train)
        out["training_size"] = {n: {k: float((ROUTERS[k](**cfg[k]).fit(data.vectors[order[:n]], y[order[:n]], TEAMS).probabilities(data.vectors[s.val]).argmax(1) == y[s.val]).mean()) for k in ROUTERS}
                                for n in (250, 500, 1000, 2000, 4000, len(order))}
        repeats.append(out)
        log.info("repeat %d (%.0f s): %s", r, time.time() - start, {k: round(v["accuracy"], 4) for k, v in out["routers"].items()})
    save("development", {"data": {**data.audit, **corpus.describe(data.tickets)}, "mapping": mapping, "repeats": repeats,
                         "held_out": [{"new_val": s.new_val_intents, "new_test": s.new_test_intents} for s in data.splits]})
    freeze(repeats)


def fingerprint() -> str:
    """Hash of everything that defines the experiment: the three config files."""
    return hashlib.sha256(b"".join((ROOT / "config" / f"{n}.yaml").read_bytes() for n in ("teams", "costs", "experiment"))).hexdigest()


def choose(repeats: list[dict]) -> dict:
    """Pick router, calibrator and signals by fixed rules on validation results."""
    def average(get):
        return float(np.mean([get(r) for r in repeats]))
    router = max((f"{f}/{k}" for f, k in CANDIDATES), key=lambda n: average(lambda r: r["routers"][n]["macro_f1"]))
    return {"router": router, "calibrator": min(CALIBRATORS, key=lambda c: average(lambda r: r["routers"][router]["calibration"][c]["log_loss"])),
            "signals": max(SIGNAL_SETS, key=lambda s: average(lambda r: r["detectors"][router][s]["auroc"]))}


def freeze(repeats: list[dict]) -> None:
    """Write down every choice before any test ticket is scored.

    The choice averages over repeats, and a test ticket of one repeat can be a validation ticket of another. `alone` records
    what each repeat would have chosen by itself, so the report can check that this made no difference.
    """
    picked = choose(repeats)
    save("frozen", {"config_sha256": fingerprint(), "rules": {"router": "highest validation macro-F1", "calibrator": "lowest out-of-fold validation log-loss", "signals": "highest cross-validated AUROC on validation-only new intents"},
                    **picked, "policy": "three-way", "alone": [choose([r]) for r in repeats], "settings": [r["tuning"]["best"] for r in repeats]})
    log.info("frozen: %s", picked)


# ---------------------------------------------------------------- final test

def final() -> None:
    frozen, data = load("frozen"), prepare()
    if frozen["config_sha256"] != fingerprint():
        raise RuntimeError("the configuration changed after development. Run `python -m autopilot develop` again before the final test.")
    chosen, costs, teams = frozen["router"], Costs.load(), corpus.team_names()
    t, y = data.tickets, data.tickets.team.to_numpy()
    rows, systems, per_repeat = {f"{f}/{k}": [] for f, k in CANDIDATES}, [], []
    for r, s in enumerate(data.splits):
        truth = np.r_[y[s.test], y[s.new_test], np.full(len(data.off_topic), -1)]
        kind = np.r_[np.full(len(s.test), FAMILIAR), np.full(len(s.new_test), NEW_ISSUE), np.full(len(data.off_topic), OFF_TOPIC)]
        base = pd.DataFrame({"repeat": r, "kind": kind, "row": np.r_[s.test, s.new_test, np.arange(len(data.off_topic))], "team": truth})
        base["cluster"] = np.r_[["g%d" % g for g in t.group.to_numpy()[s.test]], ["i:" + i for i in t.intent.to_numpy()[s.new_test]], ["o%d" % i for i in range(len(data.off_topic))]]
        shape = None
        for f, k in CANDIDATES:
            m = System(data, s, frozen["settings"][r], f, k, frozen["calibrator"], frozen["signals"], shape=shape)
            shape = m.shape
            frame = score_parts(m, base)
            rows[f"{f}/{k}"].append(frame)
            if f"{f}/{k}" == chosen:
                systems.append(m)
        log.info("repeat %d scored", r)
    rows = {k: pd.concat(v, ignore_index=True) for k, v in rows.items()}
    main = rows[chosen]
    main.round(6).to_csv(SAVED / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    save("final", {"chosen": chosen, "calibrator": frozen["calibrator"], "signals": frozen["signals"], "routers": {k: summarise_router(v, systems[0].costs) for k, v in rows.items()},
                   "comparisons": compare(rows, chosen), "chosen_detail": detail(main, costs), "calibration": calibration_on_test(systems, data), "detection": detection_on_test(systems),
                   "sensitivity": sensitivity(systems, main), "mappings": other_mappings(data, frozen), "split_check": split_check(data, frozen), "speed": speed(data, frozen),
                   "alone": [{**c, "same_as_frozen": all(c[k] == frozen[k] for k in c)} for c in frozen["alone"]], "floors": [m.floor for m in systems], "router_miss_on_new_val": [m.miss for m in systems], "teams": teams})
    log.info("done")


def score_parts(m: System, base: pd.DataFrame) -> pd.DataFrame:
    """Every test ticket with its prediction, signals and the action of every policy."""
    parts = ("test", "new_test", "off")
    p, u, sig = (np.concatenate([d[k] for k in parts]) for d in (m.p, m.u, m.sig))
    out = base.copy()
    out["likeliest"], out["confidence"], out["unfamiliar"] = p.argmax(1), p.max(1), u
    for i, n in enumerate(novelty.SIGNALS):
        out[n] = sig[:, i]
    for n, (action, team) in m.policies(p, u).items():
        out[f"action: {n}"], out[f"team: {n}"] = action, team
    return out


def interval(value, frame, **kw) -> list[float]:
    return list(cluster_bootstrap(value, frame.cluster, draws=CFG["bootstrap"], **kw))


def policy_table(frame: pd.DataFrame, costs: Costs) -> dict:
    """Cost and behaviour of every policy on the final test, pooled over repeats, with 95% intervals."""
    out, cost = {}, {}
    truth, kind = frame.team.to_numpy(), frame.kind.to_numpy()
    for n in [c[8:] for c in frame if c.startswith("action: ")]:
        action, team = frame[f"action: {n}"].to_numpy(), frame[f"team: {n}"].to_numpy()
        cost[n] = 1000 * costs.realised(action, team, truth, kind)
        out[n] = policy_summary(costs, action, team, truth, kind)
        out[n]["cost_interval"] = interval(cost[n], frame, stratum=kind, share=costs.mix)
        for k, name in ((FAMILIAR, "familiar"), (NEW_ISSUE, "new_issue")):
            part = frame[(kind == k) & (action == AUTOMATE)]
            if len(part):
                out[n][name]["error_interval"] = interval(part[f"team: {n}"] != part.team, part)
        fraud = (kind == FAMILIAR) & (truth == corpus.team_names().index("fraud"))
        out[n]["fraud_automated_to_wrong_team"] = float(((action == AUTOMATE) & (team != truth))[fraud].mean())
    for n in out:
        out[n]["saving_of_three_way"] = interval(cost[n] - cost["three-way"], frame, stratum=kind, share=costs.mix)
    return out


def summarise_router(frame: pd.DataFrame, costs: Costs) -> dict:
    known = frame[frame.kind == FAMILIAR]
    right = known.likeliest == known.team
    per = [classification(g.team.to_numpy(), g.likeliest.to_numpy(), TEAMS) for _, g in known.groupby("repeat")]
    n = "three-way"
    a = policy_summary(costs, frame[f"action: {n}"].to_numpy(), frame[f"team: {n}"].to_numpy(), frame.team.to_numpy(), frame.kind.to_numpy())
    return {"accuracy": interval(right, known), "accuracy_by_repeat": [p["accuracy"] for p in per], "macro_f1": float(np.mean([p["macro_f1"] for p in per])), "macro_f1_by_repeat": [p["macro_f1"] for p in per],
            "accuracy_on_new_intents": float((lambda q: (q.likeliest == q.team).mean())(frame[frame.kind == NEW_ISSUE])), "three_way": a}


def compare(rows: dict, chosen: str) -> list[dict]:
    """Chosen router against each alternative on the same tickets. Five comparisons, so each interval is 99% (Bonferroni for 95% overall)."""
    known = {k: v[v.kind == FAMILIAR].reset_index(drop=True) for k, v in rows.items()}
    right = {k: (v.likeliest == v.team).to_numpy(float) for k, v in known.items()}
    return [{"against": k, "difference": interval(right[chosen] - right[k], known[k], level=1 - 0.05 / (len(rows) - 1))} for k in rows if k != chosen]


def detail(frame: pd.DataFrame, costs: Costs) -> dict:
    """Everything the report says about the chosen system."""
    known, new = frame[frame.kind == FAMILIAR], frame[frame.kind == NEW_ISSUE]
    c = classification(known.team.to_numpy(), known.likeliest.to_numpy(), TEAMS)
    coverage, risk = risk_coverage(reliability(known.confidence.to_numpy()[:, None], known.unfamiliar), known.likeliest == known.team)
    plain_c, plain_r = risk_coverage(known.confidence, known.likeliest == known.team)
    pick = np.unique(np.linspace(len(coverage) * .05, len(coverage) - 1, 120).astype(int))
    held = []
    for cluster, g in new.groupby("cluster"):
        auto = g["action: three-way"] == AUTOMATE
        held.append({"intent": cluster[2:], "team": corpus.team_names()[g.team.iloc[0]], "tickets": len(g), "router_right": float((g.likeliest == g.team).mean()), "flagged": float((g["action: three-way"] == FLAG).mean()),
                     "automated": float(auto.mean()), "automated_wrong": float((auto & (g["team: three-way"] != g.team)).mean())})
    by_repeat = [{"automated": float((g["action: three-way"] == AUTOMATE).mean()), "error_among_automated": float((g["team: three-way"] != g.team)[g["action: three-way"] == AUTOMATE].mean())} for _, g in known.groupby("repeat")]
    cost_by_repeat = {n[8:]: [policy_summary(costs, *(g[c].to_numpy() for c in (n, "team: " + n[8:], "team", "kind")))["cost_per_1000"] for _, g in frame.groupby("repeat")] for n in frame if n.startswith("action: ")}
    return {"classification": c, "policies": policy_table(frame, costs), "cost_by_repeat": cost_by_repeat, "familiar_by_repeat": by_repeat, "held_out_intents": held,
            "risk_coverage": {"coverage": coverage[pick], "risk": risk[pick], "coverage_confidence": plain_c[pick], "risk_confidence": plain_r[pick]}}


def calibration_on_test(systems, data) -> dict:
    out = {}
    for name in ("raw", "p"):
        p, y = np.vstack([getattr(m, name)["test"] for m in systems]), np.concatenate([m.y[m.s.test] for m in systems])
        out["before" if name == "raw" else "after"] = {"ece": confidence.calibration_error(p, y), "log_loss": confidence.negative_log_likelihood(p, y), "brier": confidence.brier(p, y), "bins": confidence.calibration_bins(p, y)}
    p, y = np.vstack([m.p["new_test"] for m in systems]), np.concatenate([m.y[m.s.new_test] for m in systems])
    out["new_intents"] = {"mean_confidence": float(p.max(1).mean()), "accuracy": float((p.argmax(1) == y).mean())}
    return out


def detection_on_test(systems) -> dict:
    """Can each signal tell familiar tickets from new issues and from off-topic messages? The 5% cut comes from validation tickets."""
    out = {}
    for name, columns in SIGNAL_SETS.items():
        per = []
        for m in systems:
            if len(columns) == 1:
                s, ref = {k: v[:, columns[0]] for k, v in m.sig.items()}, m.sig["val"][:, columns[0]]
            else:
                d = novelty.Detector(columns).fit(m.sig["val"], m.sig["new_val"])
                s = {k: d.score(v) for k, v in m.sig.items()}
                ref = s["val"]
            per.append({"new_issue": novelty.auroc(s["test"], s["new_test"]), "off_topic": novelty.auroc(s["test"], s["off"]), "new_caught": novelty.caught_at(s["test"], s["new_test"], reference=ref),
                        "off_caught": novelty.caught_at(s["test"], s["off"], reference=ref), "false_flags": novelty.caught_at(s["test"], s["test"], reference=ref)})
        out[name] = {k: {"mean": float(np.mean([p[k] for p in per])), "sd": float(np.std([p[k] for p in per], ddof=1))} for k in per[0]}
    return out


def sensitivity(systems, main) -> list[dict]:
    """Change one assumption at a time, re-derive every policy from validation tickets, and price it on the test tickets."""
    base = Costs.load()

    def mix(new):
        rest = 1 - new - base.mix[2]
        return (rest, new, base.mix[2])
    cases = [("Default", "", base)] + [("Cost of a wrong route", f"x{v}", base.change(wrong_times=v)) for v in (.25, .5, 2, 4)] + [("Cost of people's time", f"x{v}", base.change(people_times=v)) for v in (.25, .5, 2, 4)]
    cases += [("Agent accuracy", f"{v:.0%}", base.change(agent_accuracy=v)) for v in (.85, .90, 1.0)] + [("Cost of an unnoticed new issue", f"${v}", base.change(unnoticed=float(v))) for v in (0, 2, 10, 20)]
    cases += [("Share of new issues", f"{v:.0%}", base.change(mix=mix(v))) for v in (0, .02, .10, .20)]
    truth, kind, out = main.team.to_numpy(), main.kind.to_numpy(), []
    for name, value, costs in cases:
        actions = {}
        for m in systems:
            m.set_costs(costs)
            for n, (a, t) in m.policies(*(np.concatenate([d[k] for k in ("test", "new_test", "off")]) for d in (m.p, m.u))).items():
                actions.setdefault(n, []).append((a, t))
        joined = {n: tuple(np.concatenate(z) for z in zip(*v)) for n, v in actions.items()}
        out.append({"assumption": name, "value": value, "policies": {n: policy_summary(costs, a, t, truth, kind) for n, (a, t) in joined.items()}})
    for m in systems:
        m.set_costs(base)
    return out


def other_mappings(data: Data, frozen: dict) -> dict:
    """Repeat the final test of the chosen system under two other team maps, with the same settings and splits."""
    f, k = frozen["router"].split("/")
    names, intents = corpus.team_names(), data.tickets.intent
    swapped = intents.map(corpus.team_table(swap_borderline=True).set_index("intent").team).map(names.index).to_numpy()
    _, clustered = check_mapping(data)
    flat = replace(Costs.load(), wrong=np.full(TEAMS, Costs.load().wrong.mean()))     # clusters have no agreed harm level
    out = {}
    for name, y, costs in (("own", data.tickets.team.to_numpy(), Costs.load()), ("borderline intents moved", swapped, Costs.load()), ("made by clustering", clustered, flat)):
        got = []
        for r, s in enumerate(data.splits):
            m = System(data, s, frozen["settings"][r], f, k, frozen["calibrator"], frozen["signals"], y=y, costs=costs)
            p, u = np.vstack([m.p["test"], m.p["new_test"]]), np.r_[m.u["test"], m.u["new_test"]]
            truth, kind = np.r_[y[s.test], y[s.new_test]], np.r_[np.zeros(len(s.test), int), np.ones(len(s.new_test), int)]
            a, team = m.policies(p, u)["three-way"]
            q = policy_summary(costs, a, team, truth, kind)
            got.append([float((m.p["test"].argmax(1) == y[s.test]).mean()), q["familiar"]["automated"], q["familiar"]["error_among_automated"], q["new_issue"]["flagged"], q["new_issue"]["automated"], q["new_issue"]["error_among_automated"]])
        out[name] = dict(zip(("accuracy", "automated", "error_among_automated", "new_flagged", "new_automated", "new_error_among_automated"), np.mean(got, 0).tolist()))
    return out


def split_check(data: Data, frozen: dict) -> dict:
    """How much would ignoring near-duplicates have flattered the results? Same intents, same sizes, rows shuffled freely."""
    y, out = data.tickets.team.to_numpy(), {}
    for name in dict.fromkeys(("tfidf/linear", frozen["router"])):
        f, k = name.split("/")
        grouped, loose = [], []
        for r, s in enumerate(data.splits):
            pool = np.random.default_rng(r).permutation(np.concatenate([s.train, s.val, s.test]))
            for bucket, tr, te in ((grouped, s.train, s.test), (loose, pool[:len(s.train)], pool[-len(s.test):])):
                if f == "minilm":
                    a, b = data.vectors[tr], data.vectors[te]
                else:
                    v = tfidf(frozen["settings"][r]["tfidf_kind"])
                    a, b = v.fit_transform(data.tickets.text.to_numpy()[tr]), v.transform(data.tickets.text.to_numpy()[te])
                bucket.append(float((ROUTERS[k](**frozen["settings"][r][name]).fit(a, y[tr], TEAMS).probabilities(b).argmax(1) == y[te]).mean()))
        out[name] = {"near_duplicates_kept_together": float(np.mean(grouped)), "ignored": float(np.mean(loose))}
    return out


def speed(data: Data, frozen: dict, n: int = 200) -> dict:
    """Milliseconds to handle one ticket at a time on this machine, encoder included."""
    f, k = frozen["router"].split("/")
    m, encoder, took = System(data, data.splits[0], frozen["settings"][0], f, k, frozen["calibrator"], frozen["signals"]), Encoder(), []
    for text in data.tickets.text.to_numpy()[m.s.test[:n + 1]]:
        start = time.perf_counter()
        m.explain(encoder.encode([text]))
        took.append(time.perf_counter() - start)
    seconds = float(np.median(took[1:]))          # the first call includes loading the model
    return {"median_ms": 1000 * seconds, "p95_ms": 1000 * float(np.quantile(took[1:], .95)), "usd_per_1000": 1000 * seconds / 3600 * load_config("costs")["compute_hourly"]}
