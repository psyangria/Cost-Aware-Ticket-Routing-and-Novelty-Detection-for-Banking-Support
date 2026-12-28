# Methodology: what was done and why

## 1. Data

**Pooling.** The published BANKING77 train and test files are pooled and split again, for two reasons. Near-duplicates cross the published boundary, and the published split has every intent on both sides, so it cannot test unseen issues. The cost is that these scores are not comparable with published BANKING77 results, which also predict 77 intents rather than 7 teams.

**Cleaning.** Only encoding and whitespace are repaired. Lower-casing and stripping punctuation changed validation accuracy by 0.2 points, too little to justify altering what a live system would receive.

**Near-duplicates.** Two messages are linked if their sets of 4-character pieces overlap by at least 0.7 (Jaccard). Linked messages form a group, and a group never crosses a boundary. At 0.6, chains of links merge unrelated messages into a group of 2,805. At 0.8, clear paraphrases are missed.

Did it matter? **Hardly.** Accuracy with and without the grouping differs by 0.4 points or less, in no consistent direction. The precaution is kept because that could not be known beforehand.

## 2. Team map

Seven teams, with one rule: *a ticket belongs to the team with the authority to resolve it*, not the team whose product it mentions. Tie-breaks are ordered and written in `config/teams.yaml`. For example, an unrecognised cash withdrawal goes to fraud, not to cash withdrawals.

The map was drawn from intent names and sample messages, and checked three ways:

1. **Against wording.** For 70% of intents, the most similarly worded other intent has the same team (15% by chance). The rest are mostly deliberate: "a withdrawal I didn't make" reads like "my withdrawal is pending" but needs a different team.
2. **Against a different judgement.** Eight borderline intents were moved to their runner-up team and the final test repeated.
3. **Against no judgement.** The final test was repeated with seven teams formed by clustering.

The main conclusions held in all three: high automation with under 2% errors on familiar tickets, and fewer than half of new issues flagged. A second human labeller would be better evidence, and there was none.

## 3. Splits

Each of five repeats divides the intents and the messages:

| Part | Contents | Used for |
|---|---|---|
| Train | 60% of familiar messages | Fitting; tuning by 4-fold grouped cross-validation |
| Validation | 20% of familiar messages | Calibration, error cap, choosing between systems |
| New, validation | All messages of 8 hidden intents | Training and choosing the unfamiliarity detector |
| Test | 20% of familiar messages | Final test only |
| New, test | All messages of 12 other hidden intents | Final test only |
| Off-topic | 1,000 non-financial messages from another dataset | Final test only; never seen in development |

Folds are balanced by team, because a desk with team labels has no intents to balance on. Intents are used only to decide what to hide.

## 4. Routers

Two kinds of features (the message's own words; a pretrained meaning vector) are crossed with three ideas of what a team looks like (one direction; its nearest examples; several centres). Crossing them shows *why* something works, not only which system wins.

**Not included:** a fine-tuned transformer, because it adds long training and makes "why did it say that?" harder to answer, while nearest neighbours can show the past tickets behind each decision. It might score higher. A large language model was left out because it needs a paid service.

**Macro-F1** picks the router, so small teams such as fraud count as much as large ones.

## 5. Confidence

Raw nearest-neighbour votes understate confidence. **Temperature scaling** raises all probabilities to one shared power fitted on validation tickets. It beat isotonic regression on log-loss for every router, because one number is harder to overfit than seven curves.

## 6. Unfamiliar tickets

Four signals: low confidence, distance to the five closest past tickets, distance to the closest cluster centre, and Mahalanobis distance to the closest team. A logistic regression combines them. It is trained on familiar validation tickets against the 8 validation-only intents, and judged on intents it was not trained on.

**Base rate.** New tickets are common in the validation set but assumed to be 7% of real traffic. The learned odds are corrected for that. Without the correction, the system would flag far too much.

**Why not confidence alone?** Confidence asks "which team, given that it is one of these?" A new kind of ticket breaks the "given".

## 7. The decision

For a ticket with team probabilities *p* and chance *u* of being unfamiliar, the expected cost of each action is:

| Action | If familiar | If unfamiliar |
|---|---|---|
| Automate to team *j* | Σ pᵢ × cost of misrouting team *i*'s ticket, over *i* ≠ *j* | router's error rate on new intents × average misroute cost + unnoticed-issue cost |
| Ask an agent | review time + agent error × misroute cost | review time + higher agent error × misroute cost + unnoticed-issue cost |
| Flag | specialist time + small error × misroute cost | the same |

The cheapest action wins, with one constraint: a ticket may be automated only if its **reliability**, (1 − *u*) × top probability, exceeds a floor.

**The floor** keeps errors among automated familiar tickets under 2%. Starting from the most reliable 40% of validation tickets, the floor is loosened in 2% steps for as long as the 95% upper confidence bound on the error rate stays under 2%, and it stops at the first failure. Because the order is fixed and nothing is tried after a failure, testing many floors does not weaken the guarantee. A simulation in `tests/test_core.py` checks this. In practice the cap changed little here, because the cost rule was already cautious.

**What the guarantee does not cover:** new kinds of issue. It assumes future tickets resemble validation tickets.

**Where the rule is imperfect.** With perfect probabilities, choosing the cheapest expected action could never lose to a fixed threshold. It does lose in 7 of 20 settings, so the probabilities for unfamiliar tickets are not perfect. The error cap also adds a small cost.

## 8. Costs

All in `config/costs.yaml`, all assumed. The least certain is the $5 for a new issue passing unnoticed, and it matters: at $0, no new issues are flagged at all. Computing costs well under a cent per 1,000 tickets and never affects a decision.

Agents' mistakes enter as averages, because no person routed these tickets.

## 9. Uncertainty

Five repeats show how much depends on *which* issues are new. Intervals use a bootstrap over clusters: near-duplicate groups for familiar tickets, whole intents for new ones. Treating messages as independent would make the intervals for new issues far too narrow. The chosen router is compared with five others using 99% intervals (Bonferroni).

## 10. Changes made during development

All were made on validation results, before the first final test:

- The error-cap walk first started at 10% of tickets (about 180). One mislabelled ticket could block all automation, so it now starts at 40%.
- The number of cluster centres and the neighbour weighting were best at the edge of their search ranges, so both ranges were widened.

After the final test, only reporting was added: costs per split, and the check on per-split choices. No setting changed.
