# Error analysis

Final test of the chosen system, all five splits. A message can appear in more than one split.

## Familiar tickets: 79 wrong routes out of 8,633 automated

**Where.** The largest group is deposits sent to transfers (17), then transfers sent to card payments (10) and deposits sent to fees and exchange (8). The worst intent is `balance_not_updated_after_bank_transfer` (14 errors).

**Three causes, from reading them:**

| Cause | Example | Right team | Sent to |
|---|---|---|---|
| The message does not say enough | "Why am I still waiting for a transfer?" | Deposits | Outgoing transfers |
| The benchmark label is doubtful | "Why does my card continually get declined?" | Outgoing transfers | Card payments and cash |
| A real miss | "I think my wallet fell out on the Tube today! … How do I cut off the card?" | Fraud and security | Card services |

In the first case nobody could tell whether the money is coming in or going out. A form asking "sending or receiving?" would fix more than a better model. In the second, the system's answer looks better than the label. These were still counted as errors, and nothing was relabelled.

**Fraud.** Six different fraud messages were automated to the wrong team. The wallet message and "I am seeing a weird payment showing up that I know I did not make" are the serious ones. A real system should send any message about loss, theft or unknown payments to fraud by rule, whatever the model says.

**Length.** Messages of five words or fewer have a 1.4% error rate among automated tickets, against 0.8% to 1.0% for longer ones.

## Familiar tickets sent to people

376 familiar tickets (4.1%) were flagged by mistake and 187 (2.0%) were sent to an agent. The router's best guess was right for about 75% of each group, against 97.7% overall. So both lanes do collect harder tickets, but three in four did not need a person.

## New kinds of issue: 10% silently misrouted

Results are all-or-nothing by intent. Four of the worst:

| Unseen intent | Automated to the wrong team | Where they went | Why |
|---|---|---|---|
| `balance_not_updated_after_bank_transfer` | 64% | Outgoing transfers | Same words, opposite direction |
| `card_swallowed` | 62% | Card payments and cash | Most messages mention a cash machine |
| `supported_cards_and_currencies` | 44% | Fees and exchange | "Which currencies" sounds like exchange |
| `lost_or_stolen_card` | 38% | Card services | "I lost my card" is close to "I need a new card" |

They share a pattern: **the words are familiar, only the need is new.** Distance from past tickets cannot see that, because the distance is small. The last row is the most worrying, since a desk that had never handled a lost card would send it to card services with confidence.

This also shows how much the measured risk depends on the team map. The third row is an intent marked as borderline in `config/teams.yaml`.

## Off-topic messages: 2.8% automated

Many are not truly off-topic. "How do I set up a direct deposit" and "when is my paycheck arriving" come from a work-related section of the other dataset, and a bank might well answer them. The true miss rate is probably lower than 2.8%.

## What would help most

1. A rule that always sends loss, theft and unknown payments to fraud.
2. Asking "sending or receiving?" when a transfer message is ambiguous.
3. A weekly human check of a random sample of automated tickets. It is the only way to find new issues that look familiar.
