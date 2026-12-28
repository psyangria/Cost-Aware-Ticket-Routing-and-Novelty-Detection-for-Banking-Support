"""The saved results, the README and the dashboard must agree with the saved predictions."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autopilot import study
from autopilot.economics import AUTOMATE, FLAG, Costs

ROOT = Path(__file__).resolve().parents[1]
FINAL = study.load("final")
MAIN = FINAL["chosen_detail"]["policies"]["three-way"]


@pytest.fixture(scope="module")
def predictions():
    return pd.read_csv(ROOT / "reports" / "data" / "predictions.csv.gz")


def test_headline_numbers_follow_from_the_predictions(predictions):
    d = predictions
    known, new, off = (d[d.kind == k] for k in range(3))
    auto = known["action: three-way"] == AUTOMATE
    assert auto.mean() == pytest.approx(MAIN["familiar"]["automated"])
    assert (known["team: three-way"] != known.team)[auto].mean() == pytest.approx(MAIN["familiar"]["error_among_automated"])
    assert (new["action: three-way"] == FLAG).mean() == pytest.approx(MAIN["new_issue"]["flagged"])
    assert (off["action: three-way"] == FLAG).mean() == pytest.approx(MAIN["off_topic"]["flagged"])
    assert (known.likeliest == known.team).mean() == pytest.approx(FINAL["routers"][FINAL["chosen"]]["accuracy"][0])


def test_cost_follows_from_the_predictions(predictions):
    d, c = predictions, Costs.load()
    per = [sum(c.mix[k] * c.realised(*(d[d.kind == k][n] for n in ("action: three-way", "team: three-way", "team", "kind"))).mean() for k in range(3))]
    assert 1000 * per[0] == pytest.approx(MAIN["cost_per_1000"])


def test_readme_quotes_the_saved_results():
    text = (ROOT / "README.md").read_text()
    p, rows = FINAL["chosen_detail"]["policies"], FINAL["sensitivity"]
    simple = "confidence >= 0.90"
    quotes = [f"automates {100 * MAIN['familiar']['automated']:.1f}% of familiar tickets, with {100 * MAIN['familiar']['error_among_automated']:.1f}%", f"flags {100 * MAIN['off_topic']['flagged']:.0f}% of messages",
              f"flags only {100 * MAIN['new_issue']['flagged']:.0f}%", f"Another {100 * MAIN['new_issue']['automated'] * MAIN['new_issue']['error_among_automated']:.0f}% go",
              f"**${MAIN['cost_per_1000']:.0f} per 1,000 tickets**", f"${p[simple]['cost_per_1000']:.0f} for", f"${p['automate all']['cost_per_1000']:.0f} for", f"${p['all to agents']['cost_per_1000']:,.0f} for",
              "${:.0f} saving over the simple rule (95% interval ${:.0f} to ${:.0f})".format(*p[simple]["saving_of_three_way"]),
              "{} of 5 splits, and in {} of the 20".format(sum(a > b for a, b in zip(*(FINAL["chosen_detail"]["cost_by_repeat"][k] for k in (simple, "three-way")))), sum(s["policies"][simple]["cost_per_1000"] > s["policies"]["three-way"]["cost_per_1000"] for s in rows)),
              f"{100 * FINAL['calibration']['new_intents']['mean_confidence']:.0f}% confident on average and {100 * FINAL['calibration']['new_intents']['accuracy']:.0f}% accurate"]
    quotes += [f"({100 * v['accuracy'][1]:.1f} to {100 * v['accuracy'][2]:.1f}) | {v['macro_f1']:.3f}" for v in FINAL["routers"].values()]
    missing = [q for q in quotes if q not in text]
    assert not missing and len(rows) == 20


def test_every_link_in_the_documents_works():
    for page in [ROOT / "README.md", ROOT / "reports" / "results.md", *(ROOT / "docs").glob("*.md")]:
        for link in re.findall(r"\]\((?!http)([^)#]+)\)", page.read_text()):
            assert (page.parent / link).exists(), f"{page.name}: {link}"


def test_final_used_the_frozen_choices():
    frozen = study.load("frozen")
    assert frozen["config_sha256"] == study.fingerprint()
    assert (FINAL["chosen"], FINAL["calibrator"], FINAL["signals"]) == (frozen["router"], frozen["calibrator"], frozen["signals"])


def test_final_refuses_to_run_after_a_config_change(monkeypatch):
    monkeypatch.setattr(study, "fingerprint", lambda: "different")
    monkeypatch.setattr(study, "prepare", lambda: None)
    with pytest.raises(RuntimeError, match="configuration changed"):
        study.final()


@pytest.fixture(scope="module")
def data():
    try:
        return study.prepare()
    except Exception as e:      # no network and nothing cached
        pytest.skip(f"data or encoder unavailable: {type(e).__name__}")


def test_real_splits_do_not_leak(data):
    from autopilot.partition import assert_no_leakage
    hidden = [i for s in data.splits for i in s.new_test_intents]
    assert len(hidden) == len(set(hidden)) == 60
    for s in data.splits:
        assert_no_leakage(data.tickets, s)


def test_shuffled_labels_give_chance_accuracy(data):
    """If accuracy survived meaningless labels, something would be leaking."""
    from autopilot.routers import Neighbours
    s, y = data.splits[0], data.tickets.team.to_numpy()
    fake = np.random.default_rng(0).permutation(y[s.train])
    got = (Neighbours(20, 32).fit(data.vectors[s.train], fake, 7).probabilities(data.vectors[s.test]).argmax(1) == y[s.test]).mean()
    assert got < 0.25


def test_dashboard_runs_and_its_costs_match_the_report(data):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=300).run()
    assert not app.exception
    shown = next(d.value for d in app.dataframe if "Policy" in d.value).set_index("Policy")["Cost per 1,000 tickets"]
    assert shown["Three-way (this project)"] == pytest.approx(MAIN["cost_per_1000"])
    app.text_input[0].set_value("asdf what is the weather in Paris").run()
    assert not app.exception and app.warning and "unfamiliar" in app.warning[0].value
