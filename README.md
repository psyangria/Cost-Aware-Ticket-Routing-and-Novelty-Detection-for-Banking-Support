# Ticket Autopilot

**Route a support ticket automatically, ask a person, or flag it as something new.**

## The problem

A bank's support desk gets thousands of short messages a day, and each must reach the right team. Automating that is easy until it goes wrong: a stolen-card report sent to the fees team costs far more than the minute it saved. And the desk's history usually records only *which team* handled a ticket, not what it was about.

So the question is not "how accurate is the classifier?" but **which tickets can be automated safely, and what should happen to the rest?**

## The answer

![Where each kind of ticket ends up](reports/figures/lanes.png)

On held-out messages from a public banking benchmark, the system:

- **automates 93.9% of familiar tickets, with 0.9% of those going to the wrong team**
- **flags 97% of messages that are not banking questions**
- **flags only 47% of tickets about a new kind of issue.** Another 10% go to the wrong team with nobody told

The last point is the main limitation. Noticing that a ticket is *off-topic* is nearly solved. Noticing that it is a *new problem in familiar words* is not.

## How it works

```
message ──► MiniLM vector ──► 1. ROUTER       vote of the most similar past tickets ──► calibrated probability per team
                         └──► 2. DETECTOR     four signals ──► probability that this is unfamiliar
                                                        │
                              3. DECISION     expected cost of each action, with a 2% cap on automated errors
                                              └──► automate  |  ask an agent  |  flag for a specialist
```

![Dashboard](reports/figures/dashboard.png)

## What I found

### Similar past tickets beat a linear model, but only with good features

| Router | Accuracy (95% interval) | Macro-F1 |
|---|---|---|
| **MiniLM + nearest neighbours** | **97.7%** (97.3 to 98.0) | 0.974 |
| MiniLM + cluster centres | 97.0% (96.6 to 97.4) | 0.968 |
| TF-IDF + logistic regression | 96.3% (95.8 to 96.8) | 0.961 |
| MiniLM + logistic regression | 95.9% (95.4 to 96.4) | 0.956 |
| TF-IDF + nearest neighbours | 92.2% (91.4 to 92.9) | 0.919 |
| TF-IDF + cluster centres | 90.4% (89.5 to 91.2) | 0.901 |

One team handles many different requests, so its tickets form several clusters. One cluster centre per team reaches a macro-F1 of only 0.79 on validation tickets; 80 per team reach 0.96. Nearest neighbours take that idea to its limit. With TF-IDF features the order reverses, because two people describe the same problem in different words.

### Confidence does not notice new problems

On intents the model had never seen, it was 90% confident on average and 66% accurate. Distance from past tickets is a much better alarm.

![Detection by signal](reports/figures/detection.png)

### The cheapest rule depends on your costs

Under the assumed costs, the three-way policy costs **$554 per 1,000 tickets**, against $595 for "automate if 90% confident", $819 for automating everything and $1,678 for sending everything to agents.

The $41 saving over the simple rule (95% interval $13 to $68) is real but not universal. It appeared in 4 of 5 splits, and in 13 of the 20 cost settings tested.

![Sensitivity](reports/figures/sensitivity.png)

**Use the three-way policy when** wrong routes are expensive, new issues are common, or people's time is cheap relative to mistakes. **Use the simple rule when** new issues are rare or specialist time is scarce. The dollars come from [stated assumptions](config/costs.yaml), not from a company.

Full tables: [reports/results.md](reports/results.md). What goes wrong and why: [docs/error_analysis.md](docs/error_analysis.md). Why each choice was made: [docs/methodology.md](docs/methodology.md).

## Why the numbers can be trusted

- **No near-duplicate leakage.** 38% of the benchmark's published test messages share a near-duplicate group with its training messages. This project pools the data and makes its own split, with each group kept on one side.
- **Truly unseen issues.** Each split hides 12 intents completely. A separate 8 are used to build the detector. Over five splits, 60 of the 77 intents take a turn at being unseen.
- **Choices frozen before the test.** Tuning uses training and validation tickets only and writes `reports/data/frozen.json`. The final step reads it and refuses to run if the configuration has changed.
- **Honest intervals.** They resample whole near-duplicate groups and whole intents, not single messages.

## Limits

- One benchmark of short, clean English messages. A live desk has longer, messier tickets.
- The team map is my own judgement about who can resolve each request. Moving eight borderline intents to their runner-up team changed little on familiar tickets (97.2% accuracy, 93.2% automated), but errors among automated new issues rose from 21% to 25%.
- The share of new issues in real traffic (5%) is a guess, and the policy depends on it.
- I had seen earlier results on this dataset before designing the study, so the test is held out but not fully blind.
- The five splits share tickets. Choosing the model within each split alone gives the same choice in 4 of 5.
- Nothing here was deployed.

## Run it

Needs Python 3.11 or newer (tested on 3.13).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

streamlit run app/dashboard.py    # the dashboard, from saved results
python -m autopilot all           # rebuild every result: about 15 minutes on two CPU cores
pytest                            # tests
```

The first run downloads the data (about 4 MB) and the encoder (about 90 MB) and checks both against recorded hashes. After that it works offline. On the same machine, a rerun reproduces the predictions exactly. A rebuild in a fresh install gave the same headline numbers, with a few secondary figures differing by up to 0.3 points, because recomputed embeddings differ by tiny rounding errors. If huggingface.co is blocked, put the encoder files in `data/encoder/`. There are no paid services.

## Layout

| Path | Contents |
|---|---|
| `config/` | Team map, cost assumptions, experiment settings |
| `src/autopilot/` | `corpus` and `partition` (data), `features` and `routers` (models), `confidence` and `novelty` (trust), `economics` and `decision` (policy), `study` (experiment), `report` |
| `app/` | Streamlit dashboard |
| `reports/` | Results and figures; `data/` holds the saved outputs the dashboard reads |
| `docs/` | Methodology and error analysis |
| `tests/` | Unit tests, leakage checks, and checks that this page matches the results |

## Data, models and credits

- **BANKING77** by Casanueva et al. (2020), CC BY 4.0: the banking messages.
- **CLINC150** by Larson et al. (2019), CC BY 3.0: 1,000 off-topic messages.
- **[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)** by Sentence Transformers, Apache 2.0: the frozen text encoder, pinned to one revision.
- Built with scikit-learn, PyTorch, Transformers and Streamlit. 

MIT licence.
