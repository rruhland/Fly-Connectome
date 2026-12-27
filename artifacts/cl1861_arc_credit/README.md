# CL1861 · Could the learner tell whether its own paddle powered the rise?

**The speed estimate identified 17 of 19 score changes. It also reversed one and invented four changes.** The total count error exceeded the height-only baseline. Keep this estimate out of action selection by itself.

Compare CL1813's 48 ordinary records and CL1820's 24 varied records with 23 [CL1857](../cl1857_travel_rebound/README.md) and 46 [CL1853](../cl1853_visible_clearance/README.md) generated alternatives. Of 72 possible cyclic comparisons, 26 generated no new file because CL1853 reproduced the prior movement. This measurement includes only newly generated alternatives. The ordinary trajectories are shared across comparisons. These are known simulation records.

## Recovering the movement from two flights

The learner uses a stationary side view, the apparent radius of a held ball, public delivery timestamps and encoder records after the release. Gravity correction turns each side of an apparent low into a line. Omit the exposure at the low itself because it can mix two movements. Intersect the lines to estimate the launch speed and rise, assuming Earth gravity, a 20 mm radius and short free flights. Estimate relative rebound ratio *e* on the initial low using the visible blade. With upward-positive speeds, infer subsequent surface speed as (outgoing + *e* × incoming) / (1 + *e*). This approximates normal impact using vertical motion. Off-center strikes, changing restitution, flex, image scale and fast rotations can violate these assumptions.

The alternative optical speed follows the blade directly. For joint motion, align the visible blade with the [local encoder tangent](../../scripts/continual/opening_replay.py) by minimizing absolute disagreement after subtracting a constant offset. Compare with a 40 ms prior. This fitted offset includes apparent geometry and arm dynamics. The mean difference from the simulated event time after alignment was still 23.8 ms on 375 estimates.

## How much of the signal was trustworthy?

An award needs ≥45 mm rise and >50 mm/s upward blade speed, starting with physical contact two before expiry and capped at five. Height alone omits the speed check. Compare 141 sequences containing 221 awards, then the signs of changes across 69 matched pairs. A difference of two counts contributes two absolute errors and one sign. The [grader](../../scripts/continual/arc_credit_score.py) sees contact labels only after optical extraction.

| Reading | Awards missed / extra | Correct signs / 19 | Wrong direction | False changes / 50 ties | Speed error mm/s |
|---|---|---|---|---|---|
| Inverse impact | 16 / 5 | 17 | 1 | 4 | 22.9 |
| Height only | 1 / 15 | 14 | 0 | 4 | — |
| Fixed .70 ratio | 9 / 10 | 14 | 1 | 2 | 62.3 |
| Visible blade | 10 / 5 | 16 | 2 | 4 | 26.9 |
| Aligned encoders | 29 / 9 | 11 | 5 | 6 | 52.9 |
| Fixed delay | 129 / 5 | 4 | 0 | 5 | 94.5 |

Speed errors use 365 inverse and 375 other estimated events matched by order. When an event is missed, later ordinal matches can be wrong. On the first two scored rises this estimate averaged 3.90 mm absolute error and [CL1349](../cl1349_bounce_value/README.md) 5.08 mm, each on 256 observed rises. The inverse estimate missed evidence on two sequences and exhausted visible events on 56. A record ending early leaves the remaining count unknown.

On the 72 ordinary releases losing one frame in four at each of four phases increased inverse count error from .083 to .26–.75 per release. Shifting encoder time ±33 ms gave .08 for inverse, .04–.60 for aligned encoder speed. The shift applies to encoder reads only. Exposure, availability and expiry are unchanged. [CL1862](../cl1862_arc_balance/README.md) investigates redundancy. CPU 3.36 s.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/arc_credit.py) · [Tests](../../tests/test_arc_credit.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.arc_credit_score
.venv/bin/python -m pytest -q tests/test_arc_credit.py
```
