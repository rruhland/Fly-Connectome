# How stable were the learned left strokes?

Only **one of four** [training wins](../tt1330_left_motion/README.md) survived at least six of eight perturbed movements. Together the four won 14/32 motor variations and 10/24 variations to perceived timing or position. One training miss, launch 13835, became legal on four motor and two visual variations.

| Launch | Original learned stroke | Motor changes | Visual changes |
|---|---|---:|---:|
| 10816 | Legal | 4/8 | 3/6 |
| 7951 | Legal | 6/8 | 4/6 |
| 8285 | Legal | 4/8 | 2/6 |
| 12113 | Legal | 0/8 | 1/6 |

The 14 active arrivals on other launches remained failures across all 112 motor and 84 visual variations. The four earlier wins under forced replacement also stayed failures throughout. Small changes give little evidence of a nearby transferable correction.

The [training evaluator](../../scripts/experimental/tt1332_left_stability.py) used four paired perturbations of the first three cosine components of each joint drive at .02 scale. Separately the player saw the projected crossing a quarter of a control earlier or later, one centimetre left or right, or one centimetre higher or lower. The incoming flight and initial decision to act stayed fixed. No new deployment selection or game scores.

[Plan](protocol.json) · [All results](summary.json) · [Native replay of the original movements](../tt1331_native_motion/summary.json)
