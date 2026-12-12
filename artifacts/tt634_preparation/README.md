# Do alternative preparations change what direct controllers can finish?

**Yes on the training arrivals.** The teacher’s first ten motor commands improved the number of successful finishes on 20 arrivals, decreased it on seven and tied on 32. Sixteen improvements were on earlier TT553 faults. TT553 alone as the finish gave a different set of sixteen positive labels. Both training rules proceed to [TT635](../tt635_earned_preparation/README.md).

| Live direct finish after ten controls | TT553 preparation | Repairs / losses | TT476 preparation | Repairs / losses |
|---|---:|---:|---:|---:|
| TT553 | 37/59 | 0 / 0 | 51/59 | 16 / 2 |
| TT612 overlapping forecasts | 47/59 | 12 / 2 | 51/59 | 18 / 4 |
| TT619 mean, then TT553 | 41/59 | 10 / 6 | 46/59 | 12 / 3 |
| At least one finish succeeds | 52/59 | | 57/59 | |

The last row uses hindsight. The physical branches share the same arrival and public command history through the cue. TT476 runs only during training and sees the optical and encoder history. TT612 begins its five-tick overlapping window at +10. TT619 uses the mean of three recalled joint histories at +10 for five controls. The TT610 live short grader stops active tracking at observed departure or after 26 controls and grades one outcome. It reproduced all 59 historical stock labels and the nine prior early-teacher handoffs. It cannot certify continuation or streaks. The 59 arrivals from 24 selected TT568 streaks include only the first two paid shots and eligible faults on the first eight offers of each point. Do not treat them as independent natural exposure.

Astra independently proposed the preparation crossover and measuring the number of direct finishes that work. The six-way comparison cost 509 CPU seconds, 285 in 354 short branches. Reusing the early history for the three finishes per preparation is possible if throughput becomes limiting.

[Protocol](protocol.json) · [Counts and case comparisons](summary.json) · [Practice](../../scripts/experimental/tt634_preparation.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt634_preparation "$i" & done
wait
python -m scripts.experimental.tt634_report
```
