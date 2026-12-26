# CL1367 · Training under different rebounds

[Protocol](PROTOCOL.md) · [Practice](../../scripts/continual/surface_motor.py) · [Fit](fit.json) · [Replay](../../scripts/continual/surface_motor_score.py) · [Results](results.json)

Train direct joint functions on weak, lively or mixed rebounds. Vary shoulder delay at three strengths and initialize from CL1361, preserving random draws and perturbations across practice conditions. Reward up to three consecutive hits following the initial impact, with continuous credit for contact, rise, edge distance and motion. In 320 selection cases per distribution, lively practice improved pairs from 98 to 138 but triples fell from two to one. Weak practice raised second hits from 188 to 194 and lost its single pair. Mixed practice improved pairs from 51 to 69 with two triples and five fewer second hits.

Replay on 91 active releases of 96 from CL1365. Each player opens with .55 for timing and then uses the current camera revision when available. Only the choice of readout can depend on earlier optical history. The remembered estimate comes from the original player's observations. A ratio of .64 separates weak from lively. The reversed comparison leaves the default .55 alone.

| Readout | Original shoulder, hits / pairs | Delayed, hits / pairs | Sum of lower per-drop hit counts |
|---|---:|---:|---:|
| Weak only | 78 / 13 | 74 / 12 | 73 |
| Lively only | 74 / 14 | 71 / 13 | 70 |
| Mixed only | 76 / 14 | 70 / 13 | 70 |
| Earlier estimate then revise | 76 / 12 | 76 / 13 | 73 |
| Default then revise | 75 / 11 | 75 / 13 | 72 |
| Reversed prior then revise | 72 / 12 | 71 / 13 | 69 |
| Earlier estimate alone | 78 / 13 | 75 / 12 | 73 |
| Actual rebound label, diagnostic only | 79 / 14 | 76 / 13 | 74 |
| CL1361 without projection | 77 / 14 | 73 / 12 | 72 |

On the original arm, carry and reset both scored eight on first offers and 22 on switch offers. The weak motor scored 39 below .64 vs 36 for CL1361, losing two above it. On short drops, it gained 133004 and 133023 over CL1361 without a loss. Even using the true label for selection improved total by just one over always choosing weak. Stop training specialists. Check the weak motor under [closed-loop cameras](../cl1368_surface_feedback/README.md) with and without further arm learning.

Run `python -m scripts.continual.surface_motor` then `python -m scripts.continual.surface_motor_score`. 61.64 CPU seconds.
