# CL1916 · Earlier drops identified a useful movement on new bodies

**The online choice matched the better fixed controller on each stable material.** It kept 35 powered lifts on the constant ball and gained seven on the speed-dependent ball, reaching 47 including six triples. Across the 48 offers that is 82 vs 75 always using rehearsal or 78 always using mixed. The latest lesson alone gave 79. After hidden changes the longer memory scored 76 vs 78 with latest or always mixed. No fourth powered lift. Rapid turns increased and some earlier pairs were lost. Keep both learned options experimental.

![Movement choices and actual number of lifts across new actors](history.png)

[History data](history.json.gz) · [Online choice](../../scripts/continual/recognize_motion_report.py) · [Direct actor](../../scripts/continual/recognize_motion.cjs) · [Independent reissue](../../scripts/continual/recognize_motion_score.py)

## What the learner knew

Use four new simulated setups with six releases each. Give each release two material responses, one constant and one with greater rebound at slower impacts, matched at coefficient .62 at 2 m/s. There is no evidence that either material is the user's paddle. Fit no weights on this roster. Use the [CL1908 rate readout](../cl1908_motor_rehearsal/README.md) or [CL1911 shared recovery](../cl1911_third_cycle/README.md). The latter begins identically and changes its rate calculation after the first observed low. Both give direct continuous joint commands under the established actuator and camera limits. They include prior table and bounce practice.

Reuse the public [CL1913 learner](../cl1913_rebound_curve/README.md). Estimate the apparent rebound at 1 m/s from the previous optical level and all available contrasts between earlier high and low speed contacts. Choose mixed at .70 or higher, otherwise rehearsal. Initial estimate .60. This action rule and threshold were fixed from earlier practice. Only this estimate and its supporting observations cross releases. The table-derived preparation and online encoder observer start fresh. No simulation reward, counterfactual outcomes or material labels to the learner.

For every offered drop we rendered both movements independently. Their initial observations agree and each action generates its own subsequent observations, tracking, stops and impacts. Since the only cross-drop effect is which movement to use, replay of a choice sequence can consume the selected observations and skip the unused branch. Each action on a given drop was simulated once per material. Switched histories reuse those runs. All 96 active offers started and all four extra no-release controls stayed idle. Checked issued commands and measured pitch, collisions and scores. The deployment code was unchanged.

## Results

Count successive contacts after the first with rise ≥45 mm and upward paddle speed above 50 mm/s before expiry. C and S are the two laws in the chart. On switched histories the middle two drops change material before restoration.

| Sequence of six per setup | Rehearsal | Mixed | Memory | Latest | First | Mean of all | Reset | Hindsight |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C steady | 35 | 31 | 35 | 35 | 35 | 35 | 35 | 36 |
| S steady | 40 | 47 | 47 | 44 | 42 | 45 | 40 | 49 |
| CCSSCC | 34 | 36 | 34 | 35 | 34 | 34 | 34 | 38 |
| SSCCSS | 41 | 42 | 42 | 43 | 40 | 43 | 41 | 47 |

Every arm opened on every offer. First-use powers over four setups were five on C and seven on S for memory, identical to rehearsal. Gains emerge later. On steady S the memory chose mixed 18 times, gained 2 / 0 / 3 / 2 vs rehearsal by setup and scored six triples, all six also nominally ≥50 mm and five through all 13 timing shifts at that height. Freezing active encoder updates on those chosen camera histories gave 46 powers and four triples. The legibility of the initial condition matters. Keeping only the high-speed estimate or reversing the measured slope matched reset. Pooling levels as well as contrasts tied memory. The separately rendered mixed controller also got six triples alone, so earlier experience helped decide when to use the skill. It did not have to learn that skill from scratch here.

| Memory sequence | Pairs / triples | Powers 45 / 50 | Floor 45 / 50 | First two / middle / restored | Mixed choices | Pairs lost vs rehearsal |
|---|---:|---:|---:|---:|---:|---:|
| C steady | 11 / 0 | 35 / 32 | 32 / 26 | 11 / 13 / 11 | 4 | 0 |
| S steady | 17 / 6 | 47 / 44 | 45 / 43 | 14 / 16 / 17 | 18 | 1 |
| CCSSCC | 10 / 0 | 34 / 33 | 33 / 30 | 11 / 13 / 10 | 6 | 1 |
| SSCCSS | 15 / 3 | 42 / 39 | 41 / 37 | 14 / 12 / 16 | 15 | 3 |

Floor sums individual minima over timing ±10 ms at 13 offsets. Pairs include longer runs. Hindsight picks the higher scoring action on each release. Losses vs always mixed on steady S and either switched sequence were one pair apiece. The memory did not distinguish the rapid hidden changes reliably. CCSSCC missed both triples available to mixed. The stable assignment offers little evidence of prompt recovery after a change.

## Movement costs

Five-axis measurements over the common interval on each matched pair. In each cell compare rehearsal / mixed / memory, with travel measured over the 500 ms after each actor's own expiry.

| Sequence | Rapid measured | Rapid issued | Measured °/s | Measured jerk per speed s⁻² | Mean residual travel ° |
|---|---:|---:|---:|---:|---:|
| C steady | 14 / 40 / 24 | 16 / 53 / 25 | 20.28 / 20.48 / 20.11 | 446 / 534 / 465 | .18 / .61 / .26 |
| S steady | 14 / 43 / 36 | 20 / 56 / 48 | 19.87 / 20.15 / 20.20 | 456 / 545 / 519 | .21 / .55 / .38 |
| CCSSCC | 14 / 41 / 24 | 19 / 54 / 30 | 20.16 / 20.42 / 20.05 | 448 / 537 / 478 | .21 / .65 / .31 |
| SSCCSS | 14 / 42 / 30 | 17 / 55 / 38 | 19.98 / 20.21 / 20.23 | 454 / 543 / 508 | .18 / .52 / .33 |

The movement window for 191604 on S ends before expiry under mixed. Its tail is unavailable and excluded wherever selected. Other complete tails use continued actuator simulation under held commands when necessary. Motion regressions remain substantial. These trials show conditional reuse at a price and do not qualify a real controller. Rendering 515.24 CPU seconds, verification 250.59 and chronological evaluation .43.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/recognize_motion.py) · [Tests](../../tests/test_recognize_motion.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.recognize_motion 0
.venv/bin/python -m scripts.continual.recognize_motion 1
.venv/bin/python -m scripts.continual.recognize_motion_score
.venv/bin/python -m scripts.continual.recognize_motion_report
.venv/bin/python -m scripts.continual.recognize_motion_chart
.venv/bin/python -m pytest -q tests/test_recognize_motion.py
```
