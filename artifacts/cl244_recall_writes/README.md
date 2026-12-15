# CL244 · Do writes from earlier games help this motor?

[Protocol](PROTOCOL.md) · [Intervention](../../scripts/continual/recall_writes.py) · [Results](results.json) · [A](panel-0.json) · [B](panel-1.json)

Repeat [CL226](../cl226_arrival_writes/README.md) with the [CL242](../cl242_recall_games/README.md) readout. Replay the first earned stroke in every eligible game at the common public cue and native state. All arms shared the command prefix, original camera evidence and opening. The four immediate failures offer no earned decision. Every replayed original award agreed. After each game give observers the actual online trajectory's pre-contact camera measurements, never counterfactual feedback. A supplied 26 win and 15 fault measurements. B supplied 17 and 13. These observations train a forecast, with outcomes used only to select subsets for the comparison.

| Camera memory | A legal / stable of 15 | B legal / stable of 13 | First five legal A / B | Median error in mm A / B |
|---|---:|---:|---:|---:|
| Original CL163 | 9 / 9 | 5 / 5 | 3 / 2 | — |
| Frozen prior or reset at launch | 13 / 12 | 9 / 7 | 5 / 3 | 30 / 33 |
| Cold observer with practiced motor | 11 / 10 | 9 / 7 | 4 / 3 | 55 / 75 |
| Earlier wins only | 13 / 11 | 8 / 7 | 5 / 3 | 26 / 33 |
| Earlier faults only | 13 / 12 | 8 / 7 | 5 / 3 | 26 / 36 |
| Mirror update around frozen | 13 / 12 | 9 / 7 | 5 / 3 | 32 / 37 |
| Mean residual over frozen | 12 / 11 | 8 / 8 | 4 / 3 | 39 / 62 |
| Full online | 13 / 12 | 8 / 7 | 5 / 3 | 26 / 34 |

**Stop the claim of a useful online forecast update on this roster.** Online chose a different demonstration from frozen twice on A and never on B. It saved no nominal returns and lost launch 15350 on B. Both touched the ball with movements adapted from example 42. Neither removing past wins nor removing past faults cost a nominal return. Removing the prior raised median error in both panels but only cost early wins on A. The error combines horizontal and vertical residuals with arrival time scaled by 4 m/s against a later public estimate. Stable means legal at nominal and both ±1 mm perturbations.

These are the same starts as CL226 with different priors for joint control and different online histories. The earlier result on first-five acceleration did not survive this motor change. The shared launch design can isolate a decision but cannot tell whether the online deficits later in the games came from forecasting, the previous stroke or the difficulty of the opponent response.

Run `python -m scripts.continual.recall_writes 0`, repeat with 1, then omit the number to score. CL161 environment. 574 native branches, 23.17 worker CPU seconds.
