# CL1030 · The recovery movement was sometimes silent

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/ready_drift.py) · [Results](results.json)

**Only seven of twelve clock changes coincided with at least 5 mm of estimated vertical travel during the return to Ready.** Replaying the [CL1029](../cl1029_changing_clock/README.md) adaptive commands through the simulated actuator reconstructed all issued and measured angles. Render 36 additional 30 Hz side images in the idle and return interval. Compare blade motion with the known first-drop response around the prior age.

| Mean absolute error, ms | N | Carry | Return + filter | Rigid | Startup |
|---|---:|---:|---:|---:|---:|
| All later drops | 44 | 7.59 | 6.98 | 7.30 | 10.43 |
| First after change | 12 | 16.42 | 12.58 | 10.42 | 9.75 |
| Change with ≥5 mm | 7 | 16.71 | 10.14 | 6.43 | 12.14 |
| Change below 5 mm | 5 | 16.00 | 16.00 | 16.00 | 6.40 |
| Stable | 32 | 4.28 | 4.88 | 6.13 | 10.69 |
| Held | 4 | 3.50 | 12.00 | 5.75 | 2.25 |

Leaving out session two reversed the overall gain, 7.64 vs 7.36 ms. In 102907 the arm had no movement to sense a delay change from 60 to 33 ms. The previous 61 ms estimate also survived into 102908. A hold at 102939 would have been assigned 36 ms against 58 actual. Reject this as a reliable warning. Observation study only.

Run `python -m scripts.continual.ready_drift`. 42.21 Python CPU seconds excluding Node.
