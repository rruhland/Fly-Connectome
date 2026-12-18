# CL468 · How many misses can a late joint correction rescue?

[Plan](PROTOCOL.md) · [Branches](../../scripts/continual/late_axis.py) · [Checks](../../scripts/continual/late_axis_score.py) · [Details by joint and phase](results.json)

[CL467](../cl467_revisable/README.md) histories A and B have 77 and 84 opportunities. Each includes 24 failures. Stability requires the return to be legal with the original incoming ball and with both ±1 mm vertical shifts.

| History | Original legal / stable | Any of 21 legal / stable | Failures saved stably by an early / late change | Stable opening rescues |
|---|---|---|---|---|
| A | 53 / 49 | 62 / 57 | 5 / 2 | 1 |
| B | 60 / 56 | 69 / 65 | 5 / 3 | 1 |

All 20 interventions changed commands on each offer. Original contacts and award sides matched. Early and late probes overlapped in what they could save. Each history yielded just five stable rescues in hindsight, below the required six. Every stable rescue already had contact. Some originally legal but fragile successes could also become stable. Even choosing with hindsight, only 76 and 83 offers could touch the ball. Stop learning a choice among these probes. Test coordinated changes against measured contact effects.

From CL467 run `python -m scripts.continual.native_batch late_axis 0 1 2 3` and `python -m scripts.continual.late_axis_score`. Primary, 8,109 branches, 213.02 worker CPU seconds.
