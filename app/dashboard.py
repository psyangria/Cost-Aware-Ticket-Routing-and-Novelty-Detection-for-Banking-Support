"""streamlit run app/dashboard.py

Single tickets are decided live by the frozen system fitted on split 1. The cost tab re-prices all five splits.
Other aggregate numbers come from reports/data/final.json.
"""
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autopilot import load_config, study  # noqa: E402
from autopilot.economics import AUTOMATE, FAMILIAR, NEW_ISSUE, OFF_TOPIC, REVIEW, Costs  # noqa: E402
from autopilot.features import Encoder  # noqa: E402
from autopilot.novelty import SIGNALS  # noqa: E402
from autopilot.report import BLUE, GREY, ORANGE, POLICY, ROUTER, SIGNAL, YELLOW  # noqa: E402

st.set_page_config("Ticket Autopilot", layout="wide")
F = study.load("final")
TEAMS = [t["title"] for t in load_config("teams")["teams"].values()]
KINDS = {"A familiar issue": FAMILIAR, "A kind of issue the system never saw": NEW_ISSUE, "Not a banking question": OFF_TOPIC}
percent = lambda *names: {n: st.column_config.NumberColumn(format="percent") for n in names}


@st.cache_resource(show_spinner="Fitting the system on all five splits. The first start takes about two minutes.")
def system():
    frozen, data = study.load("frozen"), study.prepare()
    f, k = frozen["router"].split("/")
    fitted = [study.System(data, s, frozen["settings"][i], f, k, frozen["calibrator"], frozen["signals"]) for i, s in enumerate(data.splits)]
    return data, fitted, Encoder()


@st.cache_data
def held_out() -> pd.DataFrame:
    d = pd.read_csv(study.SAVED / "predictions.csv.gz")
    return d[d.repeat == 0]


data, fitted, encoder = system()
live = fitted[0]
main = F["chosen_detail"]["policies"]["three-way"]
st.title("Ticket Autopilot")
st.write("Routes a bank's support tickets when it is safe to, asks a person when it is unsure, and flags tickets unlike anything it has seen.")
page = st.tabs(["Try a ticket", "Performance", "Costs", "New kinds of issue"])

with page[0]:
    source = st.radio("Ticket", ["Write one", *KINDS], horizontal=True, help="The last three draw real messages that were held out of training.")
    truth = None
    if source == "Write one":
        text = st.text_input("Message", "Someone used my card to buy something and it wasn't me")
    else:
        pool = held_out().query("kind == @KINDS[@source]")
        number = st.number_input("Held-out example", 1, len(pool), 1, help="In random order.")
        row = pool.sample(frac=1, random_state=1).iloc[number - 1]
        off = KINDS[source] == OFF_TOPIC
        text = (data.off_topic if off else data.tickets).text.iloc[int(row["row"])]
        truth = "none" if off else TEAMS[int(row.team)]
        st.text_input("Message", text, disabled=True, key=f"shown-{source}-{number}")
    if text.strip():
        live.set_costs(Costs.load())
        r = live.explain(encoder.encode([text]))
        p, team = r["probabilities"], TEAMS[r["team"]]
        if r["action"] == AUTOMATE:
            st.success(f"**Automate: send to {team}.** Familiar enough and reliable enough to route without a person.")
        elif r["action"] == REVIEW:
            st.info(f"**Ask an agent.** Best guess: {TEAMS[int(p.argmax())]}, but the risk of a wrong route costs more than two minutes of an agent's time.")
        else:
            st.warning("**Flag as unfamiliar.** This does not look like past tickets. A specialist should see it, because the team suggestion below may mean nothing.")
        a, b, c, d = st.columns([1.5, 1, 1.2, 1.5])
        a.metric("Predicted team", TEAMS[int(p.argmax())])
        b.metric("Confidence", f"{p.max():.0%}", help="Calibrated on validation tickets. Only meaningful if the ticket is familiar.")
        c.metric("Chance it is unfamiliar", f"{r['unfamiliar']:.0%}", help="Assumes 7% of incoming tickets are unfamiliar, as set in config/costs.yaml.")
        d.metric("True team", truth or "unknown")
        left, right = st.columns([3, 2])
        left.caption("Most similar past tickets")
        near = data.tickets.iloc[r["similar"]]
        left.dataframe(pd.DataFrame({"Message": near.text.to_numpy(), "Team": [TEAMS[t] for t in near.team], "Similarity": r["similarity"].round(2)}), hide_index=True, width="stretch")
        right.caption("Expected cost of each action")
        right.dataframe(pd.DataFrame({"Action": ["Automate", "Ask an agent", "Flag"], "Expected cost": r["expected"]}), hide_index=True, column_config={"Expected cost": st.column_config.NumberColumn(format="$%.2f")})
        if r["action"] != AUTOMATE and r["expected"].argmin() == AUTOMATE:
            right.caption(f"Automating looks cheapest, but reliability {r['reliability']:.0%} is under the {live.floor:.0%} needed to respect the 2% error cap.")
        with st.expander("All teams and unfamiliarity signals"):
            x, y = st.columns(2)
            x.dataframe(pd.DataFrame({"Team": TEAMS, "Probability": p}).sort_values("Probability", ascending=False), hide_index=True, column_config=percent("Probability"))
            typical = live.sig["val"]
            y.dataframe(pd.DataFrame({"Signal": [SIGNAL[s] for s in SIGNALS], "Stranger than this share of familiar tickets": [(typical[:, i] < r["signals"][i]).mean() for i in range(4)]}), hide_index=True,
                        column_config=percent("Stranger than this share of familiar tickets"))

with page[1]:
    a, b, c, d = st.columns(4)
    a.metric("Familiar tickets automated", f"{main['familiar']['automated']:.1%}")
    b.metric("Wrong team among those", f"{main['familiar']['error_among_automated']:.1%}")
    c.metric("Off-topic messages flagged", f"{main['off_topic']['flagged']:.0%}")
    d.metric("New kinds of issue flagged", f"{main['new_issue']['flagged']:.0%}")
    st.caption("Final test, five splits of BANKING77 with 12 unseen intents each, plus 1,000 off-topic messages from CLINC150. A public benchmark, not a live desk.")
    st.subheader("Routers")
    t = pd.DataFrame([{"Router": ROUTER[k], "Accuracy": v["accuracy"][0], "low": v["accuracy"][1], "high": v["accuracy"][2], "Macro-F1": round(v["macro_f1"], 3), "On unseen intents": v["accuracy_on_new_intents"], "Chosen": k == F["chosen"]} for k, v in F["routers"].items()]).sort_values("Accuracy", ascending=False)
    axis = alt.Chart(t).encode(y=alt.Y("Router", sort=t.Router.tolist(), title=None, axis=alt.Axis(labelLimit=260)), color=alt.condition("datum.Chosen", alt.value(BLUE), alt.value(GREY)))
    st.altair_chart((axis.mark_rule(strokeWidth=2).encode(x=alt.X("low", title="Accuracy on familiar tickets (95% interval)", scale=alt.Scale(zero=False), axis=alt.Axis(format="%", tickCount=6)), x2="high")
                     + axis.mark_circle(size=120, opacity=1).encode(x="Accuracy", tooltip=["Router", alt.Tooltip("Accuracy", format=".1%")])).properties(height=230), width="stretch")
    st.dataframe(t[["Router", "Accuracy", "Macro-F1", "On unseen intents"]], hide_index=True, column_config=percent("Accuracy", "On unseen intents"))
    left, right = st.columns([3, 2])
    m = np.array(F["chosen_detail"]["classification"]["confusion"])
    cells = pd.DataFrame([{"True team": TEAMS[i], "Predicted team": TEAMS[j], "Tickets": int(m[i, j]), "share": m[i, j] / m[i].sum()} for i in range(7) for j in range(7)])
    grid = alt.Chart(cells).encode(x=alt.X("Predicted team", sort=TEAMS, axis=alt.Axis(labelAngle=-35, labelLimit=180)), y=alt.Y("True team", sort=TEAMS, axis=alt.Axis(labelLimit=180)))
    left.subheader("Confusion matrix")
    left.altair_chart((grid.mark_rect().encode(color=alt.Color("share", legend=None, scale=alt.Scale(range=["#ffffff", "#0e3d7e"], interpolate="rgb")), tooltip=["True team", "Predicted team", "Tickets"])
                       + grid.transform_filter("datum.Tickets > 0").mark_text().encode(text="Tickets", color=alt.condition("datum.share > 0.5", alt.value("white"), alt.value("#191919")))).properties(height=400), width="stretch")
    right.subheader("Per team")
    q = F["chosen_detail"]["classification"]
    right.dataframe(pd.DataFrame({"Team": TEAMS, "Precision": q["precision"], "Recall": q["recall"]}), hide_index=True, column_config=percent("Precision", "Recall"))

with page[2]:
    st.info("These dollars come from assumptions, not from a company. Move the sliders to see which conclusions depend on them. Every policy is re-derived from validation tickets, then priced on the test tickets of all five splits.")
    a, b, c = st.columns(3)
    wrong = a.select_slider("Cost of a wrong route, times the default", [.25, .5, 1, 2, 4], 1)
    people = a.select_slider("Cost of people's time, times the default", [.25, .5, 1, 2, 4], 1)
    unnoticed = b.slider("Cost of an unnoticed new issue, $", 0, 20, 5)
    accuracy = b.slider("Agent accuracy", .85, 1.0, .95, .01)
    share = c.slider("Share of tickets that are new issues", 0, 20, 5, format="%d%%") / 100
    c.caption("Off-topic messages stay at 2% of tickets.")
    costs = Costs.load().change(wrong_times=wrong, people_times=people, agent_accuracy=accuracy, unnoticed=float(unnoticed), mix=(0.98 - share, share, 0.02))
    outcome, truth, kind = {}, [], []
    for m in fitted:
        m.set_costs(costs)
        for name, pair in m.policies(*(np.concatenate([q[k] for k in ("test", "new_test", "off")]) for q in (m.p, m.u))).items():
            outcome.setdefault(name, []).append(pair)
        truth += [m.y[m.s.test], m.y[m.s.new_test], np.full(len(data.off_topic), -1)]
        kind += [np.full(len(m.s.test), FAMILIAR), np.full(len(m.s.new_test), NEW_ISSUE), np.full(len(data.off_topic), OFF_TOPIC)]
        m.set_costs(Costs.load())
    truth, kind, rows = np.concatenate(truth), np.concatenate(kind), []
    for name, pairs in outcome.items():
        v = study.policy_summary(costs, *(np.concatenate(z) for z in zip(*pairs)), truth, kind)
        rows.append({"Policy": POLICY[name], "Cost per 1,000 tickets": v["cost_per_1000"], "Familiar automated": v["familiar"]["automated"], "Wrong among those": v["familiar"]["error_among_automated"], "New issues flagged": v["new_issue"]["flagged"]})
    t = pd.DataFrame(rows).sort_values("Cost per 1,000 tickets")
    st.altair_chart(alt.Chart(t).mark_bar(cornerRadiusEnd=4, height=20).encode(x=alt.X("Cost per 1,000 tickets", axis=alt.Axis(format="$,.0f")), y=alt.Y("Policy", sort=t.Policy.tolist(), title=None, axis=alt.Axis(labelLimit=280)),
                    color=alt.condition(alt.datum.Policy == POLICY["three-way"], alt.value(BLUE), alt.value(GREY)), tooltip=["Policy", alt.Tooltip("Cost per 1,000 tickets", format="$,.0f")]).properties(height=250), width="stretch")
    st.dataframe(t, hide_index=True, column_config={**percent("Familiar automated", "Wrong among those", "New issues flagged"), "Cost per 1,000 tickets": st.column_config.NumberColumn(format="$%.0f")})

with page[3]:
    st.write(f"Twelve intents at a time were hidden from training. **{main['new_issue']['flagged']:.0%}** of their tickets were flagged, but **{main['new_issue']['automated'] * main['new_issue']['error_among_automated']:.0%}** were sent to the wrong team with nobody told.")
    names = {"familiar": "Familiar issue", "new_issue": "New kind of issue", "off_topic": "Not a banking question"}
    lanes = [("Automated, right team", BLUE), ("Automated, wrong team", ORANGE), ("Sent to an agent", GREY), ("Flagged as unfamiliar", YELLOW)]
    z = pd.DataFrame([{"Ticket": names[k], "Outcome": lanes[i][0], "Share": share, "order": i} for k in names for i, share in enumerate((main[k]["automated"] * (1 - main[k]["error_among_automated"]), main[k]["automated"] * main[k]["error_among_automated"], main[k]["review"], main[k]["flagged"]))])
    st.altair_chart(alt.Chart(z).mark_bar(height={"band": 0.7}, stroke="white").encode(x=alt.X("Share", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])), y=alt.Y("Ticket", sort=list(names.values()), title=None, axis=alt.Axis(labelLimit=220)),
                    color=alt.Color("Outcome", sort=[x for x, _ in lanes], scale=alt.Scale(domain=[x for x, _ in lanes], range=[c for _, c in lanes]), legend=alt.Legend(orient="top", title=None)), order="order", tooltip=["Ticket", "Outcome", alt.Tooltip("Share", format=".1%")]).properties(height=230), width="stretch")
    st.subheader("Which signal notices?")
    st.dataframe(pd.DataFrame([{"Signal": SIGNAL[k], "AUROC, new issue": round(v["new_issue"]["mean"], 3), "AUROC, off-topic": round(v["off_topic"]["mean"], 3), "New issues caught": v["new_caught"]["mean"], "Familiar flagged by mistake": v["false_flags"]["mean"]} for k, v in F["detection"].items()]),
                 hide_index=True, column_config=percent("New issues caught", "Familiar flagged by mistake"))
    st.subheader("Every intent that took a turn at being unseen")
    h = pd.DataFrame(F["chosen_detail"]["held_out_intents"]).sort_values("automated_wrong", ascending=False)
    st.dataframe(pd.DataFrame({"Intent": h.intent, "Right team": [TEAMS[F["teams"].index(t)] for t in h.team], "Automated to the wrong team": h.automated_wrong, "Flagged": h.flagged, "Router right": h.router_right, "Tickets": h.tickets}), hide_index=True,
                 column_config=percent("Automated to the wrong team", "Flagged", "Router right"))
