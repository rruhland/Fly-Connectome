# CL1500 · The weaker paddle still sent four openings short

[Retrospective protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/impact_gap.py) · [Results](results.json) · [Tests](../../tests/test_impact_gap.py)

**Keep this as a diagnostic.** On [CL1497](../cl1497_optical_action/PROTOCOL.md)'s six medium openings, the alternative movement increased estimated drive and correctly anticipated the approximate normal response. Only one cleared the net legally. Four of the remaining five would fall short even at the best forward and vertical angle in a gravity-only calculation. The other shot hit the net despite a favorable calculation. Later peak speed is also common in successful stock returns.

Compare all 12 first approaches from each constant practice bank. The two banks have identical incoming public histories through the first request on each launch. The stock and medium blocks use **different launches**. The original bank assumed a normal impulse coefficient of 1.89 in practice and the alternative assumed 1.527. Both assumed .9 tangential retention. These are historical simulations, inspected before writing this analysis. No new actions, qualification, hardware or learning test.

## Speed and distance

Medians in m/s except the ratio. Drive includes rotation of the face under the estimated contact point. Forward and upward speeds come from the archived grading event at separation.

| Paddle and practice | Legal | Public drive | Public ratio | Forward / upward exit | Below gravity-only limit |
|---|---:|---:|---:|---|---:|
| Stock, original | 6/6 | 1.062 | 1.907 | 3.897 / 3.058 | 0 |
| Stock, alternative | 6/6 | 1.363 | 1.933 | 4.278 / 3.799 | 0 |
| Medium, original | 0/6 | 1.015 | 1.486 | 2.504 / 2.289 | 6 |
| Medium, alternative | 1/6 | 1.342 | 1.534 | 2.844 / 2.818 | 4 |

For each medium alternative opening, use the optical encounter time relative to the forecast reference plane at y = −1.53 m. A positive difference does not itself indicate an error. The motor can choose a different intercept. Distance below is the measured distance to the net at separation.

| Launch | Arrival minus plane forecast, ticks | Drive | Distance, m | Best clearance, mm | Actual |
|---|---:|---:|---:|---:|---|
| 8887 | 2.53 | 1.644 | 1.624 | +434 | Legal |
| 8241 | 3.54 | 1.171 | 1.710 | −33 | Own half |
| 7270 | 4.28 | 1.508 | 1.716 | −7 | Own half |
| 10468 | 3.27 | 1.423 | 1.663 | +251 | Net |
| 5697 | 4.03 | 1.261 | 1.733 | −23 | Own half |
| 3966 | 3.55 | 1.109 | 1.732 | −451 | Own half |

If the release height is z, distance d and squared forward plus upward speed S, the maximum center height at the net under gravity alone is z + S/(2g) − gd²/(2S). Subtract .9325 m for the table, net and ball radius. This omits aerodynamic forces, spin and any change in the motion needed to achieve another angle. It gives no native feasibility guarantee. The 7 mm deficit in particular is small.

## Earlier motion and time uncertainty

The [CL882](../cl882_impact_recall/README.md) public optical detector reproduced all 24 logged jump ratios. Project encoder-derived blade center differences onto the estimated face normal. Take seven intervals ending at the last whole tick through estimated contact and three on each side. Each difference spans 1/60 s. The peaks below count intervals completely after the estimate.

| Paddle and practice | Three earlier speeds | At last whole read | Three later speeds | Peak interval after encounter |
|---|---|---:|---|---:|
| Stock, original | .54, .76, .93 | 1.07 | 1.13, 1.11, 1.02 | 2/6 |
| Stock, alternative | .64, .88, 1.11 | 1.30 | 1.43, 1.44, 1.40 | 4/6 |
| Medium, original | .52, .73, .92 | 1.06 | 1.06, 1.03, .82 | 0/6 |
| Medium, alternative | .78, 1.02, 1.21 | 1.36 | 1.42, 1.39, 1.36 | 4/6 |

All four medium alternative peak intervals entirely after encounter were on the four gravity-only short shots. Four stock alternative wins also had this pattern. The later movement includes feedback and possible contact effects. No causal benefit of shifting timing follows.

Use the detector's last inbound packet and up to five outbound packets, with the same short velocity propagation. Project the componentwise median outbound velocity minus .9 times the inbound velocity onto the estimated face plane. The vertical component was negative for all six medium alternative attempts, median −.171 m/s. Replacing the ball velocities with grading values while retaining the public normal gave −.227 m/s and agreed in sign on all six. Stock alternative also gave six negative values, median −.099 m/s.

The largest absolute time difference from the recorded contact was .238 tick across all 24 attempts. Shift the estimated contact by ±.25 tick, retaining packet identities and recomputing orientation and both velocities. The vertical residual stayed negative on 6/6 medium alternative, 4/6 medium original, 2/6 stock alternative and 1/6 stock original. The quarter-tick check was selected after observing those timing errors. At ±1 tick **zero** medium alternative signs survived both shifts. Motion of the plane makes this an uncertain label. The sign alone cannot identify the paddle or specify a corrective movement.

A useful falsifier would ask whether a motor trained from ordinary encoder receipts can preserve speed across the likely encounter interval at the same travel and limits. Compare with the same nominal action under a pooled lag estimate and an exchanged joint response. Require legal returns and retained bounce power on varied releases, alongside matched motion quality. A later peak by itself is insufficient.

## Reproduction

```sh
.venv/bin/python -m scripts.continual.impact_gap
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_impact_gap.py
```

Final generation recorded 1.81 CPU seconds. Shell time for initial, failed serialization and final passes plus four passing tests totaled 6.45 CPU seconds, excluding exploratory inspection. Rebuilding updates the timing field.
