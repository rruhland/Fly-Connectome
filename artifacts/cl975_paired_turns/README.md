# CL975 · When did the extra joint reversals occur?

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/paired_turns.py) · [Results](results.json)

**The CL972 learner and reset arm both made 14.05 turns/s during comparable play. Longer runs exposed more rapid turns.** Keep the original failed smoothness check. Focus next on the later commands during sustained play. The shoulder had the most measured rapid turns over full play on both panels. The elbow had the most requested rapid turns.

| Panel and duration | Paired releases | Seconds | Reversals/s | Rapid reversals/s | Median jerk/speed |
|---|---:|---:|---:|---:|---:|
| CL972 matched | 21 | 17.87 each | 14.05 / 14.05 | 1.18 / 1.85 | 599 / 614 |
| CL972 full | 21 | 74.90 / 17.87 | 19.13 / 14.05 | 3.24 / 1.85 | 710 / 614 |
| CL970 matched | 19 | 17.87 each | 14.83 / 14.61 | 1.79 / 1.18 | 577 / 582 |
| CL970 full | 19 | 76.33 / 17.90 | 18.42 / 14.64 | 2.14 / 1.17 | 628 / 582 |

Entries show measured learner / reset. Compare CL972 combined to zero on 24 familiar drops and CL970 broad to CL968 reset on 20 post-initial drops. Exclude 97217 where only the learner started and 97224, 97226 and 96809 where neither started. For each remaining pair start from the pose before the first changed pitch command. Use either the shorter duration to stopping or each arm's own duration. CL972's original movement check used a separate early observation window.

Count a sign change across samples above 3°/s on the same joint. Mark rapid when within 100 ms of its last turn. Sum across axes per second of observation. Fast changes can be purposeful. The reset arm gives little evidence for what a smooth long run would look like because it stops earlier. The paired comparison also depends on which releases activate both players. On matched CL972 drops, total reversal rates increased on ten, decreased on five and tied on six. Rapid rates decreased in every history. CL970 had the opposite rapid result, especially at the shoulder (.84 vs .28/s). Neither measure breached the 10% screen on both matched panels. Across full CL972 play, learner requests made 9.24 rapid turns/s vs 3.24 measured. Distinguish command oscillations from physical response before changing the motor.

Run `python -m scripts.continual.paired_turns` with CL972 dependencies. 5.70 Python CPU seconds. Archived simulation analysis only.
