# Isolate learning the rebound response

Updating the rebound coefficient from wrist observations reduced mean absolute height error by **34%** on four new first releases. The controller predicts the upward impulse from its estimate of normal rebound, acquired from earlier table tennis. During each drop the experimental player updates this one estimate from the incoming and outgoing track and paddle motion. Both players retain the initial gravity and horizontal bias estimates. The same feedback controller tracks the ball in both.

| New wrist release | Online error (mm) | Frozen error (mm) | Online / frozen flights |
|---|---:|---:|---:|
| 1321121201 | 14.6 | 24.4 | 21 / 20 |
| 1321121202 | 20.3 | 31.4 | 21 / 19 |
| 1321121203 | 17.6 | 19.3 | 21 / 20 |
| 1321121204 | 14.7 | 26.3 | 21 / 20 |
| Mean | 16.8 | 25.4 | |

All four pairs matched every command through initial launch and the ball's first rise. One had different separation from the moving paddle by apex. Both players stayed up for the seven-second cap on all four releases. Each error averages 15 credited flights relative to the 120 mm target. The unit of replication is a release. All releases share the [TT1320 synthetic physics](../tt1320_soft_rebound/README.md) and the TT1290 camera and body priors. No prior bounce memory. The task controller, pose, ball size and goal are supplied. The results support improved tracking within a drop. Survival, use on physical hardware and automatic skill discovery remain open.

[Plan](protocol.json) · [Physical checks and estimates](summary.json) · [Runner](../../scripts/experimental/tt1321_rebound_only.py) · [Tests](../../tests/test_tt1320_soft_rebound.py)
