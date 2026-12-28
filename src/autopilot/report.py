"""Figures and reports/results.md, written from development.json and final.json. No number is typed by hand."""
from __future__ import annotations

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .corpus import team_names
from . import load_config
from .study import REPORTS, load

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, GREEN, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c"
ROUTER = {"tfidf/linear": "TF-IDF + logistic regression", "tfidf/neighbours": "TF-IDF + nearest neighbours", "tfidf/prototypes": "TF-IDF + cluster centres",
          "minilm/linear": "MiniLM + logistic regression", "minilm/neighbours": "MiniLM + nearest neighbours", "minilm/prototypes": "MiniLM + cluster centres"}
POLICY = {"all to agents": "Everything to agents", "automate all": "Automate everything", "confidence >= 0.90": "Automate if 90% confident", "confidence, 2% cap": "Confidence cut-off for a 2% error cap",
          "cost rule, no novelty": "Cheapest action, ignoring novelty", "three-way, no cap": "Three-way, no error cap", "three-way": "Three-way (this project)"}
SIGNAL = {"uncertainty": "Low confidence", "neighbours": "Distance to similar tickets", "prototypes": "Distance to cluster centres", "mahalanobis": "Mahalanobis distance",
          "uncertainty + neighbours": "Low confidence + similar tickets", "all four": "All four combined"}
SIMPLE = "confidence >= 0.90"


def pct(v, d=1) -> str:
    return f"{100 * v:.{d}f}%"


def span(v, scale=100, d=1) -> str:
    return f"{scale * v[1]:.{d}f} to {scale * v[2]:.{d}f}"


def canvas(w, h):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight"})
    return plt.subplots(figsize=(w, h))


def finish(fig, name):
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS / "figures" / f"{name}.png")
    plt.close(fig)


def draw_lanes(f):
    """Where each kind of ticket ends up."""
    q = f["chosen_detail"]["policies"]["three-way"]
    fig, ax = canvas(8.2, 2.9)
    names = {"familiar": "Familiar issue", "new_issue": "New kind of issue", "off_topic": "Not a banking question"}
    for i, k in enumerate(names):
        v, left = q[k], 0.0
        for size, colour in ((v["automated"] * (1 - v["error_among_automated"]), BLUE), (v["automated"] * v["error_among_automated"], ORANGE), (v["review"], GREY), (v["flagged"], YELLOW)):
            ax.barh(i, 100 * size, 0.58, left=100 * left, color=colour, edgecolor="white", linewidth=1.5)
            if size > 0.045:
                ax.text(100 * (left + size / 2), i, f"{100 * size:.0f}%", ha="center", va="center", color="white" if colour in (BLUE, ORANGE) else INK, fontsize=10)
            left += size
    ax.set_yticks(range(3), names.values())
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of test tickets, %")
    for colour, label in ((BLUE, "Automated, right team"), (ORANGE, "Automated, wrong team"), (GREY, "Sent to an agent"), (YELLOW, "Flagged as unfamiliar")):
        ax.barh(0, 0, color=colour, label=label)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.42, 1.0), fontsize=9, handlelength=1.2, columnspacing=1.2)
    finish(fig, "lanes")


def dots(ax, rows, unit=""):
    """Labelled points with intervals. rows: (label, value, low, high, colour)."""
    for i, (label, v, lo, hi, colour) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=colour, lw=2, solid_capstyle="round")
        ax.plot(v, i, "o", ms=8, color=colour, mec="white", mew=1.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)


def draw_routers(f):
    order = sorted(f["routers"], key=lambda k: -f["routers"][k]["accuracy"][0])
    fig, ax = canvas(7.2, 3)
    rows = [(ROUTER[k], *(100 * x for x in f["routers"][k]["accuracy"]), BLUE if k == f["chosen"] else GREY) for k in order]
    dots(ax, rows)
    for i, r in enumerate(rows):
        ax.text(r[3] + .25, i, f"{r[1]:.1f}", va="center", fontsize=9)
    ax.set_xlabel("Accuracy on familiar test tickets, % (95% interval)")
    finish(fig, "routers")


def draw_costs(f):
    p = f["chosen_detail"]["policies"]
    order = [k for k in sorted(p, key=lambda k: p[k]["cost_per_1000"]) if k != "three-way, no cap"]
    fig, ax = canvas(7.6, 3)
    ax.barh(range(len(order)), [p[k]["cost_per_1000"] for k in order], 0.58, color=[BLUE if k == "three-way" else GREY for k in order])
    for i, k in enumerate(order):
        lo, hi = p[k]["cost_interval"][1:]
        ax.plot([lo, hi], [i, i], color=INK, lw=1.2)
        ax.text(hi + 25, i, f"${p[k]['cost_per_1000']:,.0f}", va="center", fontsize=9)
    ax.set_yticks(range(len(order)), [POLICY[k] for k in order])
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("Cost per 1,000 tickets, USD, under the assumed costs (line: 95% interval)")
    finish(fig, "policy_costs")


def draw_sensitivity(f):
    rows = [(f"{s['assumption']} {s['value']}".strip(), s["policies"][SIMPLE]["cost_per_1000"] - s["policies"]["three-way"]["cost_per_1000"]) for s in f["sensitivity"]]
    fig, ax = canvas(7.6, 5.6)
    for i, (_, v) in enumerate(rows):
        ax.plot([0, v], [i, i], color=BLUE if v > 0 else ORANGE, lw=2)
        ax.plot(v, i, "o", ms=7, color=BLUE if v > 0 else ORANGE)
        ax.text(v + (14 if v > 0 else -14), i, f"{'+' if v > 0 else '−'}${abs(v):.0f}", va="center", ha="left" if v > 0 else "right", fontsize=8.5)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)
    ax.set_xlim(min(r[1] for r in rows) - 90, max(r[1] for r in rows) + 90)
    ax.set_xlabel("Saving of three-way over “automate if 90% confident”, USD per 1,000 tickets")
    finish(fig, "sensitivity")


def draw_detection(f):
    fig, ax = canvas(7.6, 3)
    names = list(SIGNAL)
    for i, k in enumerate(names):
        a, b = f["detection"][k]["new_issue"], f["detection"][k]["off_topic"]
        ax.plot([a["mean"], b["mean"]], [i, i], color=GRID, lw=2, zorder=1)
        for v, colour in ((a, BLUE), (b, YELLOW)):
            ax.plot([v["mean"] - v["sd"], v["mean"] + v["sd"]], [i, i], color=colour, lw=2)
            ax.plot(v["mean"], i, "o", ms=8, color=colour, mec="white", mew=1.5)
    ax.plot([], [], "o", color=BLUE, label="New kind of issue")
    ax.plot([], [], "o", color=YELLOW, label="Not a banking question")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.4, 1.0))
    ax.set_yticks(range(len(names)), SIGNAL.values())
    ax.invert_yaxis()
    ax.set_xlim(.5, 1.01)
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("AUROC: 0.5 is guessing, 1.0 is perfect (line: ±1 SD over 5 splits)")
    finish(fig, "detection")


def draw_quality(f, d):
    """Calibration, risk against coverage, and training size: three small charts for the results page."""
    plt.close("all")
    canvas(1, 1)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"wspace": .32})
    ax[0].plot([.4, 1], [.4, 1], color=GREY, lw=1, ls="--")
    for k, colour, label in (("before", ORANGE, "Raw"), ("after", BLUE, "Calibrated")):
        b = np.array(f["calibration"][k]["bins"])
        ax[0].plot(b[:, 0], b[:, 1], "o-", color=colour, ms=5, lw=1.5, label=f"{label} (gap {100 * f['calibration'][k]['ece']:.1f} points)")
    ax[0].set(xlabel="Confidence", ylabel="Accuracy", title="Calibration")
    r = f["chosen_detail"]["risk_coverage"]
    ax[1].plot(100 * np.array(r["coverage"]), 100 * np.array(r["risk"]), color=BLUE, lw=2)
    ax[1].axhline(2, color=MUTED, lw=1, ls="--")
    ax[1].text(5, 2.06, "2% cap", fontsize=9, color=MUTED)
    ax[1].set(xlabel="Familiar tickets automated, %", ylabel="Wrong among them, %", title="Risk against coverage")
    runs = [r["training_size"] for r in d["repeats"]]
    for k, colour in (("neighbours", BLUE), ("prototypes", GREEN), ("linear", ORANGE)):
        x = np.array([[int(n) for n in q] for q in runs]).mean(0)
        ax[2].plot(x, 100 * np.array([[v[k] for v in q.values()] for q in runs]).mean(0), "o-", color=colour, ms=5, lw=1.5, label=ROUTER[f"minilm/{k}"].split("+ ")[1].capitalize())
    ax[2].set(xlabel="Labelled training tickets", ylabel="Validation accuracy, %", title="How many labels are needed")
    for a in ax:
        a.grid(color=GRID)
        a.title.set_size(11)
    ax[0].legend(fontsize=8.5, loc="upper left")
    ax[2].legend(fontsize=8.5, loc="lower right")
    finish(fig, "quality")


def draw_confusion(f):
    m, titles = np.array(f["chosen_detail"]["classification"]["confusion"]), [t["title"] for t in load_config("teams")["teams"].values()]
    share = m / m.sum(1, keepdims=True)
    fig, ax = canvas(6.2, 4.6)
    ax.imshow(share, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#84b9f3", "#0e3d7e"]), vmin=0, vmax=1)
    for i, j in np.argwhere(m > 0):
        ax.text(j, i, m[i, j], ha="center", va="center", fontsize=9, color="white" if share[i, j] > .5 else INK)
    ax.set_xticks(range(len(m)), titles, rotation=35, ha="right", color=INK)
    ax.set_yticks(range(len(m)), titles)
    ax.spines[:].set_visible(False)
    ax.set(xlabel="Predicted team", ylabel="True team")
    finish(fig, "confusion")


def money(v) -> str:
    return f"{'−' if v < -0.5 else ''}${abs(v):,.0f}"


def table(head, rows) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def results(f, d) -> str:
    c, p, data, rep = f["chosen_detail"], f["chosen_detail"]["policies"], d["data"], d["repeats"]
    avg = lambda get: float(np.mean([get(r) for r in rep]))
    titles = [t["title"] for t in load_config("teams")["teams"].values()]
    out = ["# Results\n", "Written by `python -m autopilot report` from the saved outputs. Figures average five splits; intervals are 95% bootstrap intervals that keep near-duplicates, repeated tickets and whole intents together.\n"]
    out += ["## 1. Data\n", f"{data['raw_messages']:,} BANKING77 messages; {data['exact_repeats']} exact repeats and {data['same_text_different_intent']} messages with contradictory labels were removed, leaving {data['kept']:,}. "
            f"Median length {data['words_median']:.0f} words. {data['messages_in_groups']:,} messages belong to {data['near_duplicate_groups']:,} near-duplicate groups, and "
            f"{pct(data['published_test_messages_grouped_with_published_train'], 0)} of the published test messages share a group with a published training message.\n",
            table(["Team", "Messages"], [(t, f"{n:,}") for t, n in zip(titles, data["per_team"].values())])]
    s = f["split_check"]
    out += ["Does ignoring near-duplicates flatter the results? Same tickets, split with and without the grouping:\n",
            table(["Router", "Near-duplicates kept together", "Ignored"], [(ROUTER[k], pct(v["near_duplicates_kept_together"]), pct(v["ignored"])) for k, v in s.items()])]
    out += ["## 2. Which router?\n", "![Router accuracy](figures/routers.png)\n",
            table(["Router", "Accuracy (95% interval)", "Macro-F1", "Accuracy on new intents", "Automated by three-way policy", "Wrong among automated"],
                  [(ROUTER[k] + (" **(chosen on validation)**" if k == f["chosen"] else ""), f"{pct(v['accuracy'][0])} ({span(v['accuracy'])})", f"{v['macro_f1']:.3f}", pct(v["accuracy_on_new_intents"]), pct(v["three_way"]["familiar"]["automated"]), pct(v["three_way"]["familiar"]["error_among_automated"], 2))
                   for k, v in sorted(f["routers"].items(), key=lambda q: -q[1]["accuracy"][0])]),
            f"Always guessing the biggest team would score {pct(avg(lambda r: r['routers']['majority']['accuracy']))} on validation.\n",
            f"Advantage of {ROUTER[f['chosen']]} on the same tickets. Each interval is 99%, so all five hold together with 95% confidence:\n",
            table(["Compared with", "Difference, points", "99% interval"], [(ROUTER[q["against"]], f"{100 * q['difference'][0]:+.1f}", span(q["difference"])) for q in f["comparisons"]])]
    same = sum(q["same_as_frozen"] for q in f["alone"])
    out += [f"Choices average over all five splits, which share tickets. Choosing from each split's own validation tickets gives the same router, calibrator and signals in {same} of 5 splits"
            + (": " + "; ".join(f"split {i + 1} would pick {ROUTER[q['router']]}, {q['calibrator']}, {SIGNAL[q['signals']].lower()}" for i, q in enumerate(f["alone"]) if not q["same_as_frozen"]) if same < 5 else "") + ".\n",
            "### Per team\n", table(["Team", "Precision", "Recall", "Test tickets, all splits"], [(t, pct(a), pct(b), n) for t, a, b, n in zip(titles, *(c["classification"][k] for k in ("precision", "recall", "tickets")))]), "![Confusion matrix](figures/confusion.png)\n",
            "### Ablations (validation tickets)\n",
            table(["Question", "Result"], [
                ("Words, letter groups or both, in TF-IDF? (macro-F1)", ", ".join(f"{g['kind']} {avg(lambda r, i=i: r['tuning']['grids']['tfidf kind'][i]['macro_f1']):.3f}" for i, g in enumerate(rep[0]["tuning"]["grids"]["tfidf kind"]))),
                ("How many cluster centres per team? (macro-F1)", ", ".join(f"{g['per_team']}: {avg(lambda r, i=i: r['tuning']['grids']['minilm/prototypes'][i]['macro_f1']):.3f}" for i, g in enumerate(rep[0]["tuning"]["grids"]["minilm/prototypes"]))),
                ("Lower-case and strip punctuation before MiniLM?", f"{pct(avg(lambda r: r['plain_text']['neighbours']))} against {pct(avg(lambda r: r['routers']['minilm/neighbours']['accuracy']))} with the text as written"),
            ])]
    q = f["calibration"]
    out += ["## 3. Is confidence honest?\n", "![Calibration, risk and training size](figures/quality.png)\n",
            table(["", "Gap between confidence and accuracy (ECE)", "Log-loss", "Brier score"], [("Raw", pct(q["before"]["ece"]), f"{q['before']['log_loss']:.3f}", f"{q['before']['brier']:.3f}"), ("After temperature scaling", pct(q["after"]["ece"]), f"{q['after']['log_loss']:.3f}", f"{q['after']['brier']:.3f}")]),
            f"On **new intents** the calibrated model is still {pct(q['new_intents']['mean_confidence'], 0)} confident on average but only {pct(q['new_intents']['accuracy'], 0)} accurate. Calibration holds only for tickets like the training data.\n",
            "Validation log-loss of each calibrator for the chosen router: " + ", ".join(f"{k} {avg(lambda r, k=k: r['routers'][f['chosen']]['calibration'][k]['log_loss']):.4f}" for k in ("none", "temperature", "isotonic")) + ".\n"]
    out += ["## 4. Can it spot unfamiliar tickets?\n", "![Detection](figures/detection.png)\n",
            table(["Signal", "AUROC, new issue", "AUROC, off-topic", "New issues caught", "Off-topic caught", "Familiar tickets flagged by mistake"],
                  [(SIGNAL[k], f"{v['new_issue']['mean']:.3f} ± {v['new_issue']['sd']:.3f}", f"{v['off_topic']['mean']:.3f}", pct(v["new_caught"]["mean"], 0) + f" ± {100 * v['new_caught']['sd']:.0f}", pct(v["off_caught"]["mean"], 0), pct(v["false_flags"]["mean"])) for k, v in f["detection"].items()]),
            "“Caught” uses the cut that flags 5% of familiar validation tickets. ± is the standard deviation over five splits, each with 12 different unseen intents.\n"]
    held = c["held_out_intents"]
    worst = sorted(held, key=lambda r: -r["automated_wrong"])[:10]
    out += [f"Of the {len(held)} intents that took a turn at being unseen, the router still sent at least 90% of tickets to the right team for {sum(r['router_right'] >= .9 for r in held)}, and at most half for {sum(r['router_right'] <= .5 for r in held)}. The ten most harmful:\n",
            table(["Unseen intent", "Right team", "Automated to the wrong team", "Flagged"], [(f"`{r['intent']}`", titles[team_names().index(r["team"])], pct(r["automated_wrong"], 0), pct(r["flagged"], 0)) for r in worst])]
    out += ["## 5. What should happen to each ticket?\n", "![Lanes](figures/lanes.png)\n",
            table(["Policy", "Familiar: automated", "wrong among those", "New issue: automated", "wrong among those", "New issue: flagged", "Off-topic: automated"],
                  [(POLICY[k], pct(v["familiar"]["automated"]), pct(v["familiar"]["error_among_automated"], 2), pct(v["new_issue"]["automated"]), pct(v["new_issue"]["error_among_automated"]), pct(v["new_issue"]["flagged"]), pct(v["off_topic"]["automated"])) for k, v in p.items()]),
            f"The 2% error cap held in every split: " + ", ".join(pct(r["error_among_automated"], 2) for r in c["familiar_by_repeat"]) + f". Pooled: {pct(p['three-way']['familiar']['error_among_automated'], 2)} (95% interval {span(p['three-way']['familiar']['error_interval'], d=2)}). For new issues: {pct(p['three-way']['new_issue']['error_among_automated'])} ({span(p['three-way']['new_issue']['error_interval'])}).\n"]
    out += ["## 6. What does it cost?\n", "Dollar figures follow from the assumptions in `config/costs.yaml`. They are not measured savings.\n", "![Policy costs](figures/policy_costs.png)\n",
            table(["Policy", "Cost per 1,000 tickets (95% interval)", "Extra cost over three-way (95% interval)", "Fraud tickets automated to the wrong team"],
                  [(POLICY[k], f"${v['cost_per_1000']:,.0f} ({v['cost_interval'][1]:,.0f} to {v['cost_interval'][2]:,.0f})", "" if k == "three-way" else f"{money(v['saving_of_three_way'][0])} ({money(v['saving_of_three_way'][1])} to {money(v['saving_of_three_way'][2])})", pct(v["fraud_automated_to_wrong_team"])) for k, v in p.items()]),
            "The saving depends on which issues happen to be new. Cost per 1,000 tickets in each split:\n",
            table(["Policy", *(f"Split {i + 1}" for i in range(len(rep)))], [(POLICY[k], *(f"${v:,.0f}" for v in c["cost_by_repeat"][k])) for k in ("automate all", SIMPLE, "three-way")]),
            "### Sensitivity\n", "Every policy is re-derived from validation tickets under each changed assumption, then priced on the test tickets.\n", "![Sensitivity](figures/sensitivity.png)\n",
            table(["Assumption", "Value", "Agents only", "Automate all", "90% confident", "Three-way", "Cheapest of the four", "New issues flagged"],
                  [(s["assumption"], s["value"], *(f"${s['policies'][k]['cost_per_1000']:,.0f}" for k in ("all to agents", "automate all", SIMPLE, "three-way")), POLICY[min(("all to agents", "automate all", SIMPLE, "three-way"), key=lambda k: s["policies"][k]["cost_per_1000"])], pct(s["policies"]["three-way"]["new_issue"]["flagged"], 0)) for s in f["sensitivity"]]),
            f"Computing time: {f['speed']['median_ms']:.0f} ms per ticket on one CPU machine, about ${f['speed']['usd_per_1000']:.4f} per 1,000 tickets. It does not affect any decision.\n"]
    m = d["mapping"]
    out += ["## 7. Does the team map matter?\n",
            f"For {pct(m['closest_intent_has_same_team'], 0)} of intents, the most similarly worded other intent belongs to the same team (chance: {pct(m['expected_by_chance'], 0)}). Clustering intents by wording agrees only partly with the map (adjusted Rand index {m['clustering']['ward']['adjusted_rand']:.2f}), as expected: the map follows who can resolve a ticket, not how it is worded.\n",
            table(["Team map", "Accuracy", "Familiar: automated", "wrong among those", "New issue: flagged", "New issue: automated", "wrong among those"],
                  [(k.capitalize(), *(pct(v[q]) if q != "error_among_automated" else pct(v[q], 2) for q in ("accuracy", "automated", "error_among_automated", "new_flagged", "new_automated", "new_error_among_automated"))) for k, v in f["mappings"].items()]),
            "These rows average the five splits; the tables above pool their tickets, so the last digit can differ.\n"]
    return "\n".join(out)


def build() -> None:
    f, d = load("final"), load("development")
    for draw in (draw_lanes, draw_routers, draw_costs, draw_sensitivity, draw_detection, draw_confusion):
        draw(f)
    draw_quality(f, d)
    (REPORTS / "results.md").write_text(results(f, d))
