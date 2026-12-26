# CL1343 · A familiar grip can hide a different release

[Protocol](PROTOCOL.md) · [Setup](../../scripts/continual/hand_release.py) · [Audit](../../scripts/continual/hand_release_score.py) · [Results](results.json)

**Earlier flights helped keep the ball on the blade but cost four powered hits.** Five of eight public activations had a match on all four image measures from [CL1342](../cl1342_release_path/README.md), compared with four on the previous short panel. This is a development challenge with a deliberately correlated release and spin. Their real relationship is unknown.

Use four new setups with different camera placements, grips, actuator responses and short drops. Each grip stays fixed for the session. Two rooms keep negative release velocity along the handle and negative transverse spin. Two reverse both for attempts 4–6 before restoration. Speeds vary between 36 and 106 mm/s and spin magnitudes between 23 and 36 rad/s. Each room has a constant .555 or .61 ball response. The [CL1339](../cl1339_short_follow/README.md) controller sees camera and arm observations. Only the preparation pitch estimate differs between players. Vision uses the relative grip calibration. Online also uses earlier flight lessons associated with wrist appearance. The first traces agree exactly.

| Across 32 releases | Vision | Online |
|---|---:|---:|
| Inward then outward image motion | 26 | 20 |
| Mean absolute first outgoing sideways speed (mm/s) | 196 | 154 |
| Third contacts including passive | 17 | 22 |
| Edge exits | 23 | 15 |
| Powered seconds | 26 | 23 |
| Consecutive powered pairs | 1 | 0 |
| Hits by room | 7,8,3,9 | 4,8,4,7 |
| First drops / four | 3 | 3 |
| Second drops / four | 4 | 4 |
| Reversed releases / six | 3 | 3 |
| Restored releases / four | 3 | 3 |

Power requires paddle speed upward over 50 mm/s and at least 45 mm subsequent rise. The first contact is excluded. Online gained a powered hit at 134324 and lost hits at 134304, 134306, 134307 and 134331 plus the second consecutive powered hit at 134330. Three losses were in a room with persistent release direction. Over 22 matched seconds, rapid reversals went from 1.36 to 1.50/s and median jerk per speed from 529 to 561/s² at lower speed, 19.42 to 18.18. Both activated on all 32 releases with no activation on four held controls and no sustained warning. Median run one. [CL1344](../cl1344_landing_credit/README.md) tests changes to retrieval and credit.

Run `python -m scripts.continual.native_batch hand_release 0 1 2 3`, then repeat for slots 4–7. Run `python -m scripts.continual.hand_release_score` to combine or append `online` and `vision` separately to regenerate individual audits first. Generation 373.44 and verification 138.08 CPU s excluding external processes.
