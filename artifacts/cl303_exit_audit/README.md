# CL303 · Why the steered shots failed

[Protocol](PROTOCOL.md) · [Native replay](../../scripts/continual/exit_audit.py) · [Diagnostic flight model](../../scripts/continual/exit_audit_score.py) · [Results](results.json)

**The fixed exit request missed the table in 28 of 84 contact projections.** The no-spin drag calculation agreed with 82 of 84 factual half or miss outcomes. Choosing the velocity from the intended landing and the contact point comes before training the arm to match a constant velocity. Simulator measurements here are for diagnosis only.

| Median unless noted | 19 displaced, original | Displaced, steered | 57 retained, original | Retained, steered |
|---|---:|---:|---:|---:|
| Forward exit, m/s | 3.30 | 1.90 | 3.48 | 4.29 |
| Vertical exit, m/s | 2.21 | 1.36 | 2.55 | 2.14 |
| Normal speed of contact point, m/s | 1.02 | 0.95 | 1.12 | 1.18 |
| Contact radius, mm | 44.6 | 75.1 | 22.3 | 29.2 |
| Front face within 76 mm, count | 19 | 10 | 57 | 55 |
| Impulse angle error, degrees | 12.3 | 8.4 | 11.0 | 4.1 |

Fourteen of the 19 displaced shots slowed forward, by 1.26 m/s at the median across all 19 pairs. Contact came 2.08 ms earlier at the median. Among retained shots just seven slowed. Applying only the original speed magnitude at the steered separation point projected three of the 19 legal, direction alone nine, both 16. A perfect match to the requested velocity projected 13 legal. These substitutions omit spin, ignore coupled changes to the collision and do not establish what the arm could cause. The original and steered contacts need not occur at the same point.

All 480 records reproduced their contact and award labels, including all five movements and both directions. The primary CL302 comparison covered twelve launches, repeated with four mounts and two goals. Seven launches account for the 19 displaced outcomes. Simulations took 55.81 worker CPU seconds. From a scratch checkout under CL161 settings run `python -m scripts.continual.exit_audit SLOT` for slots zero through three, then `python -m scripts.continual.exit_audit_score`.
