# CL1508 · Repeated releases toward the handle

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/release_learning_inward.py) · [Audit](../../scripts/continual/release_learning_inward_score.py) · [Tests](../../tests/test_release_learning_inward.py) · [Results](results.json)

**The new releases reproduced the observed direction change much more often. Only two of eight public Desk activations had a match on all four measures.** The preregistered screen retains this release family as a development stress. Neither player gained a sustained run. No change to the practiced player or safety settings.

## What changed

The [CL1502](../cl1502_release_learning/README.md) comparison had poor overlap with the public Desk 65 activations. In each of four development installations take the same first three offers followed by one held control. Keep height, mount, cameras, actuator and the practiced CL1442 player. Hold the rebound coefficient at .62. Use the corresponding [CL1343](../cl1343_hand_release/README.md) launch draws. They combine drift toward the handle with simulated rotation that can drive the ball away from it on impact. The model receives neither intervention. Compare arm updating with the frozen table-derived arm response. Both have the same wrist initialization, active camera processing and within-drop revision.

The [renderer](../../scripts/continual/desk_cameras.py) places the handle along local −y. On a level blade it projects left in the side camera. Negative x rotation adds velocity toward the handle at the ball's lower pole, so friction tends to push its center in the opposite direction. Pose and blade motion matter. Score the signs separately using actual detections. A negative image displacement relative to the face from activation to the first visible low followed by positive displacement to the next visible low counts as inward then outward. A [CL1342](../cl1342_release_path/README.md) match requires the two approach displacements to differ by at most half a held radius, low-to-low shift and rise by at most one radius each and interval by at most 32 ms.

## Camera overlap and launch outcomes

Both players gave the same counts on the first three optical measures below. The first two columns of counts refer to simulated offers. Desk matches count public activations having at least one neighbor in that row. The six with unchanged material are included in the twelve.

| Releases | Usable pairs | Inward then outward | Desk matches | Powered hits online / frozen |
|---|---:|---:|---:|---:|
| CL1502 first three per setup | 10/12 | 2/12 | 1/8 | 11 / 11 |
| Inward | 10/12 | 10/12 | 2/8 | 10 / 10 |
| CL1502 already at .62 | 6/6 | 2/6 | 1/8 | 6 / 5 |
| Inward on those seeds | 5/6 | 5/6 | 2/8 | 5 / 5 |

Median approach and low-to-low shift among readable online pairs changed from −.06 and −.39 to −.51 and +2.02 radii. The corresponding public medians were −.55 and +2.41. The matched public records were 52 and 58, previously only 52. Simulated seed 150219 matched both, so these are not two independent replications. The public records were selected activations under a different motor. They cannot establish the user's release spin or the physical cause of the flight.

Both players changed their four first-drop scores from 1, 1, 1, 0 to 1, 0, 1, 1. The .62 subset contains the middle two first drops, which went from two hits to one. Its loss on 150210 followed a first outgoing +338 mm/s along y vs +257 previously. The ball went off the edge before a second contact. Updated and frozen players gained 150228 and lost 150210 and one later hit on 150221 across the twelve. Frozen also gained 150220 and lost one later hit on 150202. These comparisons span different releases and sometimes different earlier histories. Only online vs frozen **within** a panel isolates the arm update.

## What changed through use

Online and frozen produced identical scores on each of the twelve drops despite different commands on all eight after the first drops. Each earned 3, 4 and 3 hits in successive rounds, median one per offer. The first collision never scores. The ball reversed world y direction on all twelve first collisions. On two releases (150210 and 150212) it went off the edge before another contact. On ten, the paddle rose faster than 50 mm/s at the second collision and the ball climbed at least 45 mm. Neither player earned two consecutive hits or reached three, four or eight.

Seven online trajectories reached contact three. Six still had 130–235 mm/s of upward paddle speed but rose only about 35–42 mm. The other one had already lost upward speed. Total hits for 35, 40, 45, 50 and 55 mm thresholds were 16, 12, 10, 10, 10 online vs 14, 13, 10, 9, 8 frozen. A longer run at the lower threshold cannot count as evidence of better play at the original one.

## Motion and safety

Over 9.5 seconds of shared active windows on all five axes, measured rapid turns were 13 online vs 12 frozen. Mean jerk per speed was 584 vs 561 s⁻² at mean speeds 16.57 vs 16.67 °/s. Issued rapid turns were 37 vs 39, jerk per speed 685 vs 632 s⁻² at 26.58 vs 28.78 °/s. Updates failed the motion and scoring criteria. Median / maximum measured travel during 133 ms of unchanged commands from the last active tick were .222° / 2.096° vs .184° / 2.624°. Quiet commands did not imply a stationary arm.

All 24 drops activated 133–167 ms after simulated release, leaving 20–78 ms to first contact. All eight held balls remained unauthorized. These waits do not test a real person's hand or hidden support. Keep the original guard, expiry, independent stop and limits. Do not infer a release technique or permission to operate from this simulation.

## Reproduction

Generation took 165.38 CPU seconds and generation plus the final audit 179.68 seconds including reaped children, excluding development checks and tests. The audit checked 4,648 actuator receipts. Use the archived CL1502 files, the same project Python environment with OpenCV 4.12.0 and Node, and a disposable checkout with CL1508 generated outputs absent. Keep the protocol. The audit reproduces camera and joint updates from recorded observations and reissues commands to the continuous actuator. It does not rerender cameras or independently simulate contacts.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m scripts.continual.release_learning_inward
python -m scripts.continual.release_learning_inward_score
python -m pytest -q tests/test_release_learning_inward.py
```
