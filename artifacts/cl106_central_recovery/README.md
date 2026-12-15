# CL106 · A practice-derived ready pose restores contact on all ten missed shots

[Protocol](PROTOCOL.md) · [Recovery](../../scripts/continual/central_recovery.py) · [Recount](../../scripts/continual/central_recovery_score.py) · [Scores and differences](results.json) · [Paired teacher](../cl104_advance/README.md)

**There was at least one native racket contact on every one of the 45 earned arrivals.** For the ten where CL104 had no contact, only two had a legal return and only one had an action that stayed legal across all nine starting heights. The remaining eight are still unsolved. No player knows how to choose these options from the public observations yet.

In the last 200 ms of ordinary recovery, pan moved farther from every sampled target pan on 11 arrivals. These included all ten complete misses. As a test of coordinated recovery we took the midpoint of each joint's observed range among CL089 practice proposals on separate launches, with no filtering by outcome. From the first public outgoing observation after the previous stroke, drive all five joints toward this one posture using the normal bounds. Continue for 42 to 98 controls, median 74, until the same earlier cut as CL104. All 45 preparations reached the cut. The early teacher then requests the exact same future targets, times and rates as before. No rate adjustment from CL105.

| Arrivals with an option | Original recovery | Common pose | Gained | Lost | Either |
|---|---:|---:|---:|---:|---:|
| Shallow contact of 35 | 25 | 35 | 10 | 0 | 35 |
| Shallow legal | 22 | 25 | 5 | 2 | 27 |
| Shallow reliable across nine heights | 14 | 23 | 10 | 1 | 24 |
| Deep legal of 10 | 10 | 9 | 0 | 1 | 10 |
| Deep reliable | 9 | 9 | 1 | 1 | 10 |
| All reliable of 45 | 23 | 32 | 11 | 2 | 34 |

Reliable coverage improved on each panel, from 14 to 17 and from nine to 15. Five reliable wins (#5, 16, 18, 26, 28) were unavailable even pooling the original direct stroke and both earlier teachers. This raises the full union to 35/45. Losing deep #27 fails the criterion for a universal replacement. The shallow gains justify a test with a public controller. The ten original misses are a selected subset and multiple trials on one arrival are dependent.

**Exploratory explanation.** Across the ten misses, the new pose resulted in 109 nominal contacts across 160 actions. Of the 60 interior contacts, 29 had positive paddle speed along the forward-facing normal and five were legal. The median requested speed was 1.20 m/s, while actual median speed was −.059 m/s. On the other shallow shots 346/388 interior contacts had positive speed and 231 were legal. Their corresponding median speeds were 1.15 and 1.11 m/s. Measure the arm's ability to reverse from preparation into the strike before raising any requested speed again. Contact velocity here is a diagnostic from native physics.

## Checks and reproduction

One setup attempt tried to initialize two native far drives. Constructing the replay world before the batch evaluator resolved it. The full ball event prefix matched by hash for 44 preparations. On launch 11038 leg 2 the first run stopped for a numerical discrepancy. [Repeat](../../scripts/continual/central_precision.py) of that shard checked identical event counts, keys, labels, steps and times with absolute tolerance 1e−9 for vectors only. The [maximum differences](trial-1-3.json) were 5.93e−14 m in ball position, 2.77e−12 m/s in velocity and 1.35e−11 rad/s in spin. The simulation continued from its actual state. Outcome and eligibility rules were unchanged.

The recorded shards cost 355.38 CPU seconds including replay and 2,806 native evaluations of 1,020 alternative actions with stress checks. This excludes failed jobs and launcher overhead. The early strike timing and target proposals still use future information. There is no streak credit and no live online learning claim.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# To regenerate from empty trial folders run the roundoff-checked shard first.
# .venv/bin/python -m scripts.continual.central_precision
# .venv/bin/python -m scripts.continual.central_recovery
.venv/bin/python -m scripts.continual.central_recovery_score
.venv/bin/python -m pytest -q tests/test_central_recovery.py
```
