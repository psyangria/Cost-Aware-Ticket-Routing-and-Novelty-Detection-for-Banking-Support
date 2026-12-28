# Results

Written by `python -m autopilot report` from the saved outputs. Figures average five splits; intervals are 95% bootstrap intervals that keep near-duplicates, repeated tickets and whole intents together.

## 1. Data

13,083 BANKING77 messages; 60 exact repeats and 4 messages with contradictory labels were removed, leaving 13,019. Median length 10 words. 4,786 messages belong to 1,083 near-duplicate groups, and 38% of the published test messages share a group with a published training message.

| Team | Messages |
|---|---|
| Card services | 2,698 |
| Fraud and security | 1,037 |
| Card payments and cash | 2,053 |
| Deposits | 2,345 |
| Outgoing transfers | 1,308 |
| Fees and exchange | 2,208 |
| Accounts and identity | 1,370 |

Does ignoring near-duplicates flatter the results? Same tickets, split with and without the grouping:

| Router | Near-duplicates kept together | Ignored |
|---|---|---|
| TF-IDF + logistic regression | 96.3% | 95.9% |
| MiniLM + nearest neighbours | 97.7% | 97.7% |

## 2. Which router?

![Router accuracy](figures/routers.png)

| Router | Accuracy (95% interval) | Macro-F1 | Accuracy on new intents | Automated by three-way policy | Wrong among automated |
|---|---|---|---|---|---|
| MiniLM + nearest neighbours **(chosen on validation)** | 97.7% (97.3 to 98.0) | 0.974 | 66.2% | 93.9% | 0.92% |
| MiniLM + cluster centres | 97.0% (96.6 to 97.4) | 0.968 | 65.0% | 90.0% | 0.63% |
| TF-IDF + logistic regression | 96.3% (95.8 to 96.8) | 0.961 | 71.7% | 87.0% | 0.81% |
| MiniLM + logistic regression | 95.9% (95.4 to 96.4) | 0.956 | 73.5% | 87.8% | 0.89% |
| TF-IDF + nearest neighbours | 92.2% (91.4 to 92.9) | 0.919 | 59.4% | 74.2% | 0.88% |
| TF-IDF + cluster centres | 90.4% (89.5 to 91.2) | 0.901 | 57.5% | 49.6% | 1.38% |

Always guessing the biggest team would score 19.3% on validation.

Advantage of MiniLM + nearest neighbours on the same tickets. Each interval is 99%, so all five hold together with 95% confidence:

| Compared with | Difference, points | 99% interval |
|---|---|---|
| TF-IDF + logistic regression | +1.3 | 0.7 to 1.9 |
| TF-IDF + nearest neighbours | +5.5 | 4.6 to 6.4 |
| TF-IDF + cluster centres | +7.2 | 6.2 to 8.3 |
| MiniLM + logistic regression | +1.7 | 1.1 to 2.3 |
| MiniLM + cluster centres | +0.6 | 0.2 to 1.0 |

Choices average over all five splits, which share tickets. Choosing from each split's own validation tickets gives the same router, calibrator and signals in 4 of 5 splits: split 3 would pick MiniLM + cluster centres, temperature, all four combined.

### Per team

| Team | Precision | Recall | Test tickets, all splits |
|---|---|---|---|
| Card services | 98.7% | 99.1% | 1741 |
| Fraud and security | 97.1% | 94.6% | 667 |
| Card payments and cash | 96.2% | 97.9% | 1488 |
| Deposits | 97.7% | 96.4% | 1754 |
| Outgoing transfers | 95.6% | 93.9% | 872 |
| Fees and exchange | 98.1% | 99.4% | 1617 |
| Accounts and identity | 99.2% | 99.3% | 1057 |

![Confusion matrix](figures/confusion.png)

### Ablations (validation tickets)

| Question | Result |
|---|---|
| Words, letter groups or both, in TF-IDF? (macro-F1) | word 0.940, char 0.938, word+char 0.947 |
| How many cluster centres per team? (macro-F1) | 1: 0.793, 5: 0.902, 10: 0.928, 20: 0.946, 40: 0.958, 80: 0.963 |
| Lower-case and strip punctuation before MiniLM? | 97.5% against 97.2% with the text as written |

## 3. Is confidence honest?

![Calibration, risk and training size](figures/quality.png)

|  | Gap between confidence and accuracy (ECE) | Log-loss | Brier score |
|---|---|---|---|
| Raw | 6.9% | 0.142 | 0.043 |
| After temperature scaling | 1.1% | 0.084 | 0.036 |

On **new intents** the calibrated model is still 90% confident on average but only 66% accurate. Calibration holds only for tickets like the training data.

Validation log-loss of each calibrator for the chosen router: none 0.1525, temperature 0.0989, isotonic 0.1291.

## 4. Can it spot unfamiliar tickets?

![Detection](figures/detection.png)

| Signal | AUROC, new issue | AUROC, off-topic | New issues caught | Off-topic caught | Familiar tickets flagged by mistake |
|---|---|---|---|---|---|
| Low confidence | 0.706 ± 0.024 | 0.902 | 30% ± 6 | 69% | 4.7% |
| Distance to similar tickets | 0.889 ± 0.031 | 0.998 | 42% ± 14 | 100% | 4.6% |
| Distance to cluster centres | 0.889 ± 0.030 | 0.998 | 41% ± 14 | 99% | 4.7% |
| Mahalanobis distance | 0.709 ± 0.097 | 0.997 | 23% ± 13 | 100% | 5.4% |
| Low confidence + similar tickets | 0.894 ± 0.029 | 0.998 | 44% ± 11 | 99% | 4.6% |
| All four combined | 0.907 ± 0.024 | 0.994 | 50% ± 10 | 98% | 4.6% |

“Caught” uses the cut that flags 5% of familiar validation tickets. ± is the standard deviation over five splits, each with 12 different unseen intents.

Of the 60 intents that took a turn at being unseen, the router still sent at least 90% of tickets to the right team for 18, and at most half for 19. The ten most harmful:

| Unseen intent | Right team | Automated to the wrong team | Flagged |
|---|---|---|---|
| `balance_not_updated_after_bank_transfer` | Deposits | 64% | 19% |
| `card_swallowed` | Card services | 62% | 28% |
| `supported_cards_and_currencies` | Deposits | 44% | 41% |
| `cash_withdrawal_not_recognised` | Fraud and security | 42% | 43% |
| `lost_or_stolen_card` | Fraud and security | 38% | 12% |
| `declined_card_payment` | Card payments and cash | 28% | 53% |
| `reverted_card_payment?` | Card payments and cash | 28% | 50% |
| `pending_card_payment` | Card payments and cash | 26% | 56% |
| `card_payment_not_recognised` | Fraud and security | 26% | 42% |
| `contactless_not_working` | Card services | 16% | 73% |

## 5. What should happen to each ticket?

![Lanes](figures/lanes.png)

| Policy | Familiar: automated | wrong among those | New issue: automated | wrong among those | New issue: flagged | Off-topic: automated |
|---|---|---|---|---|---|---|
| Everything to agents | 0.0% | 0.00% | 0.0% | 0.0% | 0.0% | 0.0% |
| Automate everything | 100.0% | 2.35% | 100.0% | 33.8% | 0.0% | 100.0% |
| Automate if 90% confident | 95.9% | 0.94% | 73.1% | 25.8% | 0.0% | 33.1% |
| Confidence cut-off for a 2% error cap | 96.6% | 1.05% | 76.1% | 26.6% | 0.0% | 39.1% |
| Cheapest action, ignoring novelty | 97.0% | 1.26% | 80.0% | 28.6% | 0.0% | 47.4% |
| Three-way, no error cap | 94.6% | 0.98% | 52.8% | 21.6% | 44.5% | 3.1% |
| Three-way (this project) | 93.9% | 0.92% | 48.5% | 20.2% | 46.5% | 2.8% |

The 2% error cap held in every split: 0.59%, 1.14%, 1.27%, 0.87%, 0.69%. Pooled: 0.92% (95% interval 0.69 to 1.15). For new issues: 20.2% (13.1 to 28.8).

## 6. What does it cost?

Dollar figures follow from the assumptions in `config/costs.yaml`. They are not measured savings.

![Policy costs](figures/policy_costs.png)

| Policy | Cost per 1,000 tickets (95% interval) | Extra cost over three-way (95% interval) | Fraud tickets automated to the wrong team |
|---|---|---|---|
| Everything to agents | $1,678 (1,660 to 1,699) | $1,124 ($1,086 to $1,159) | 0.0% |
| Automate everything | $819 (750 to 892) | $265 ($222 to $309) | 5.4% |
| Automate if 90% confident | $595 (545 to 648) | $41 ($13 to $68) | 2.1% |
| Confidence cut-off for a 2% error cap | $607 (557 to 661) | $53 ($25 to $81) | 2.4% |
| Cheapest action, ignoring novelty | $623 (574 to 679) | $69 ($42 to $96) | 2.1% |
| Three-way, no error cap | $549 (508 to 595) | −$5 (−$10 to $0) | 1.2% |
| Three-way (this project) | $554 (513 to 599) |  | 1.2% |

The saving depends on which issues happen to be new. Cost per 1,000 tickets in each split:

| Policy | Split 1 | Split 2 | Split 3 | Split 4 | Split 5 |
|---|---|---|---|---|---|
| Automate everything | $805 | $826 | $826 | $876 | $765 |
| Automate if 90% confident | $537 | $630 | $597 | $646 | $565 |
| Three-way (this project) | $548 | $558 | $558 | $576 | $529 |

### Sensitivity

Every policy is re-derived from validation tickets under each changed assumption, then priced on the test tickets.

![Sensitivity](figures/sensitivity.png)

| Assumption | Value | Agents only | Automate all | 90% confident | Three-way | Cheapest of the four | New issues flagged |
|---|---|---|---|---|---|---|---|
| Default |  | $1,678 | $819 | $595 | $554 | Three-way (this project) | 47% |
| Cost of a wrong route | x0.25 | $1,357 | $392 | $385 | $420 | Automate if 90% confident | 39% |
| Cost of a wrong route | x0.5 | $1,464 | $535 | $455 | $467 | Automate if 90% confident | 41% |
| Cost of a wrong route | x2 | $2,107 | $1,388 | $874 | $681 | Three-way (this project) | 54% |
| Cost of a wrong route | x4 | $2,964 | $2,527 | $1,433 | $888 | Three-way (this project) | 64% |
| Cost of people's time | x0.25 | $928 | $819 | $546 | $274 | Three-way (this project) | 76% |
| Cost of people's time | x0.5 | $1,178 | $819 | $562 | $393 | Three-way (this project) | 62% |
| Cost of people's time | x2 | $2,678 | $819 | $660 | $745 | Automate if 90% confident | 24% |
| Cost of people's time | x4 | $4,678 | $819 | $790 | $820 | Automate if 90% confident | 0% |
| Agent accuracy | 85% | $2,379 | $819 | $632 | $567 | Three-way (this project) | 49% |
| Agent accuracy | 90% | $2,029 | $819 | $613 | $561 | Three-way (this project) | 48% |
| Agent accuracy | 100% | $1,328 | $819 | $576 | $532 | Three-way (this project) | 44% |
| Cost of an unnoticed new issue | $0 | $1,428 | $569 | $345 | $298 | Three-way (this project) | 0% |
| Cost of an unnoticed new issue | $2 | $1,528 | $669 | $445 | $448 | Automate if 90% confident | 29% |
| Cost of an unnoticed new issue | $10 | $1,928 | $1,069 | $845 | $672 | Three-way (this project) | 58% |
| Cost of an unnoticed new issue | $20 | $2,428 | $1,569 | $1,345 | $853 | Three-way (this project) | 69% |
| Share of new issues | 0% | $1,369 | $430 | $228 | $247 | Automate if 90% confident | 24% |
| Share of new issues | 2% | $1,493 | $585 | $375 | $388 | Automate if 90% confident | 36% |
| Share of new issues | 10% | $1,988 | $1,209 | $961 | $794 | Three-way (this project) | 57% |
| Share of new issues | 20% | $2,607 | $1,988 | $1,694 | $1,221 | Three-way (this project) | 69% |

Computing time: 12 ms per ticket on one CPU machine, about $0.0002 per 1,000 tickets. It does not affect any decision.

## 7. Does the team map matter?

For 70% of intents, the most similarly worded other intent belongs to the same team (chance: 15%). Clustering intents by wording agrees only partly with the map (adjusted Rand index 0.36), as expected: the map follows who can resolve a ticket, not how it is worded.

| Team map | Accuracy | Familiar: automated | wrong among those | New issue: flagged | New issue: automated | wrong among those |
|---|---|---|---|---|---|---|
| Own | 97.7% | 93.9% | 0.91% | 46.7% | 48.2% | 20.8% |
| Borderline intents moved | 97.2% | 93.2% | 1.03% | 46.6% | 46.2% | 25.2% |
| Made by clustering | 98.0% | 95.6% | 0.82% | 41.9% | 55.6% | 12.0% |

These rows average the five splits; the tables above pool their tickets, so the last digit can differ.
