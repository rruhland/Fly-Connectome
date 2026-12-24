# CL876 · Learning the applied command increased shoulder and elbow reversals

[Protocol](PROTOCOL.md) · [Learning](../../scripts/continual/bound_labels.py) · [Recount](../../scripts/continual/bound_labels_score.py) · [Results](results.json) · [Tests](../../tests/test_bound_labels.py)

**Reject both rules.** Applied gained eight returns vs ordinary updating but none after removing the second start. It increased measured opening reversals from 14 to 73. Omitting the clipped observations made 42 turns and lost one return.

## Which actions went into memory?

Read back the actual reference at the next observation. For every observation in the CL875 original regression the difference between requested and applied movement was zero to tolerance unless the reference hit a limit. Exactly 395 shoulder and 386 elbow samples accounted for the 781 discrepancies out of 4,975. The response to a proposal at the limit differs from the response to a smaller movement in free space. A zero applied step can still reflect a sustained intention to move further.

Keep command history, initial coefficients, targets and scoring fixed. Applied changes the regression target to the observed increment on the affected axis. Omit removes that axis from both the normal matrix and target accumulation at every later read in the stroke. Shift removes the corresponding contribution two joints away instead. Updating continues across games. The policies followed different trajectories, so the total amounts of training differed.

| Memory | Affected joint steps | Candidate labels | Changed | Omitted |
|---|---:|---:|---:|---:|
| Original | 781 / 4975 | 95270 | 0 | 0 |
| Applied | 491 / 6295 | 118595 | 12298 | 0 |
| Omit | 590 / 4935 | 98010 | 0 | 15938 |
| Shift | 436 / 3675 | 70920 | 0 | 11759 |

## Native retention and movement

| Memory | Complete starts | Total | Median | Zeros | Reference turns | Measured turns | Whole turns / moving s |
|---|---|---:|---:|---:|---:|---:|---:|
| Frozen | 10 3 2 2 0 0 1 2 | 20 | 2 | 2 | 20 | 15 | 26.25 |
| Original | 8 3 2 1 0 0 4 1 | 19 | 1.5 | 2 | 18 | 14 | 24.55 |
| Applied | 2 11 2 2 0 2 6 2 | 27 | 2 | 1 | 84 | 73 | 29.86 |
| Omit | 2 6 1 1 0 0 6 2 | 18 | 1.5 | 2 | 54 | 42 | 26.87 |
| Shift | 1 3 1 3 0 0 2 2 | 12 | 1.5 | 2 | 26 | 22 | 25.89 |

Turns cover the first 500 ms after the opening request except for the final column. Applied lost six returns on start one vs original and saved the sixth opening. No arm saved the fifth. The two hard starts both reached contact under CL875 original play. Start five hit the net, and six landed on the arm's side. Applied increased measured opening turns in seven starts and tied on the first. The largest increases were at the shoulder (4 to 35) and elbow (2 to 30).

Reused the CL875 original and frozen games. Verified all 24 new starts under public reissue and native replay. All 57 new legal shots received replies. Applied policy p99 2.53 ms and loop 36.27 ms under parallel load. Recorded CPU 281.66 s for successful runs, verification and scoring. Same development assistance as CL875. Simulation only. Changes to the learning rule do not change limits or authorize movement.

Use CL875 dependencies and a disposable copy.

```sh
python -m scripts.continual.native_batch bound_labels 0 1 2
python -m scripts.continual.native_batch bound_labels 4 5 6
python -m scripts.continual.bound_labels_score
python -m pytest -q tests/test_bound_labels.py
```
