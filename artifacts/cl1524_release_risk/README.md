# CL1524 · Protecting openings still cost later hits

[Protocol](PROTOCOL.md) · [Training and screen](../../scripts/continual/release_risk.py) · [Results](fit.json) · [Tests](../../tests/test_release_risk.py)

**Reject before active play.** Training on spin changes and penalizing losses kept every previous powered opening on the nominal screen. Four pairs were lost. One room supplied both additional pairs in practice and none carried over to the screen. A constant response in the extra term did better.

Keep the [CL1518](../cl1518_early_drive/README.md) features, action timing, body estimator and command limits. Pair each movement with CL1442 and vary hidden initial x spin by ±3 rad/s in practice, scoring penalties for displacing hits and weighting the worst installation and spin response alongside the overall mean. Use the [CL1521](../cl1521_preload_feedback/README.md) stale optical approximation. These are 32 training examples including repeated seeds, then 24 already examined CL1519 releases. All counts are capped at three per drop.

| Candidate | Practice hits, nominal | Screen hits, nominal / −3 / +3 | Screen pairs, nominal | Mean squared change in pitch increment, nominal |
|---|---:|---|---:|---:|
| Original | 28 | 26 / 25 / 25 | 6 | 12.75 |
| CL1518 | 34 | 25 / 24 / 27 | 3 | 8.58 |
| Risk-sensitive | 30 | 22 / 23 / 25 | 2 | 9.70 |
| Constant in added term | 29 | 24 / 26 / 27 | 4 | 10.46 |
| Exchange shoulder and elbow in added term | 27 | 21 / 22 / 24 | 2 | 9.22 |

On the nominal screen, CL1442 earned 8, 3, 6, 9 and risk-sensitive training gave 7, 3, 6, 6. No room improved. The original motor was reissued exactly on every baseline exposure. The learned weights and grades reproduced on a second fit after correcting the reporting axis of the acceleration summary. Neither the benchmark nor the deployed actor changed.

Run `python -m scripts.continual.release_risk` with the output absent.
