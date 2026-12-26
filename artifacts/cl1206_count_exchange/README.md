# CL1206 · Keeping the pitch count fixed did not preserve play

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/count_exchange.cjs) · [Trial](../../scripts/continual/count_exchange.py) · [Replay](../../scripts/continual/count_exchange_score.py) · [Results](results.json)

Start from the actual feasible command. Apply the [CL1205](../cl1205_moment_share/README.md) continuous projection there to identify two joints moving in opposite correction directions. Transfer a single count between them if feasible and if the fractional reduction in modeled acceleration cost exceeds the squared deviations in predicted pitch and speed scaled by their regularizers. Keep the original command in all other cases.

**Every one of the 201 exchanges in 743 live readouts locally improved the cost. The simulated motion and play screen still failed.** Summed reduction 1.509, with maximum pitch and mean speed deviations .0373° and .00294 m/s relative to the baseline at those same states. The independent calculation checked each decision, including declined exchanges, motion histories and limits.

| Result | Exchange | [Guided reference](../cl1199_frame_play/README.md) | Exchange with joint learning frozen after setup |
|---|---:|---:|---:|
| Powered second contacts / 32 | 21 | 21 | 20 |
| Pairs / triples | 6 / 1 | 7 / 3 | 5 / 3 |
| Powered hits | 30 | 35 | 31 |
| Median / best | 1 / 4 | 1 / 5 | 1 / 5 |
| First-drop hits across four installations | 6 | 6 | 5 |

All three started 31 releases, powered two initial seconds, and had zero held activations or sustained preparation flags. Exchange lost pair 119935 and triples 119912 and 119935 against both guided and its own freeze. Matched rapid turns/s were 2.409 vs guided 2.377 with median jerk per speed 698 vs 709 and speed 13.74 vs 14.02°/s. Complete rates were 2.391 vs 2.374. Worst matched jerk per speed 1065 vs 1239 on 119928. Against its freeze rapid turns were 2.432 vs 2.076/s. Estimates that assume no further input did not anticipate the feedback trajectory. Stop this family.

With the CL1199 environment, generation and replay used 387.10 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.native_batch count_exchange 0 1 2 3
python -m scripts.continual.count_exchange_score
```
