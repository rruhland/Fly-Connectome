# CL802 · A camera reference learned from an ordinary drop recovered eight active pairs

[Protocol](PROTOCOL.md) · [Direct adjustment](../../scripts/continual/learned_ready.cjs) · [Simulation](../../scripts/continual/learned_ready.py) · [Scoring and verification](../../scripts/continual/learned_ready_score.py) · [Results](results.json) · [Independent replication](../cl803_ready_replication/README.md)

**The camera reference helped across grips. Updating it after every release had no behavioral advantage over learning it once.** Across 24 later releases, using the learned reference gained nine active pairs and displaced one, and gained six sequences through fourth and displaced one. Relative to freezing, the same pairs succeeded and two sequences through fourth were lost. The first four offers began without evidence. All controllers got one pair and one sequence through fourth on those four.

| Later 24 offers | Mean absolute pitch error ° | Active 2 / pairs / through fourth | Active hits / in band | No active hit | Missed release | Edge / settled / open | Ended near Ready |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unadjusted [CL801](../cl801_gravity_memory/README.md) | 1.67 | 18 / 8 / 4 | 40 / 10 | 6 | 1 | 17 / 2 / 5 | 4 |
| Reset with matched Ready interval | 1.67 | 18 / 8 / 4 | 40 / 10 | 6 | 1 | 17 / 2 / 5 | 4 |
| Freeze after first release | .42 | 20 / 16 / 11 | 65 / 20 | 4 | 0 | 6 / 10 / 8 | 6 |
| Continue updating | .32 | 20 / 16 / 9 | 59 / 21 | 4 | 0 | 7 / 10 / 7 | 7 |

Each history had one fixed camera. The mount changed across releases without a cue. Both learned conditions measured the ellipse again on every offer and retained within-drop motor learning. Continuing to update changed the number of pairs by +3, +1, +2 and +2 across histories vs reset. Each sign of tilt contributed +4 pairs. The neutral condition gained one and lost one. On the second release, three of four reached pairs vs two reset, two reached through fourth vs one. Including first offers, continued learning scored 17 pairs and ten through fourth on 28 starts vs nine and five reset.

## What changed physically in simulation

Take five empty-scene side images and combine the fitted blade axis with a vertical reference learned from previous optical arcs. Start each independent offer at the original reference. Request the opposite of the estimated pitch error equally across shoulder, elbow and wrist. Each axis is limited to 11 counts (.967°) in this phase, at most two counts per exchange. Use 30 simulated exchanges for approach and settling before the original wait and drop. Carry the same physical plant, flex and recurrent disturbance through the boundary. The learner receives encoder feedback relative to the new Ready target. Its accepted increments include clipping at the unchanged absolute bounds. Verify every original and adjusted command, feedback update and impact, including a restart across the held descent. A fresh exposure history starts per offer. This experiment does not simulate a continuous return from the prior trial's final posture.

Median preparation path for continued learning was 1.66° across the arm, maximum 2.52°, maximum measured step .34°. No movement remained over the last six modeled intervals. During the subsequent offer, measured reversals per moving second were 16.67, 16.80 and 16.49 for reset, frozen and continued. Jerk divided by speed was 654, 662 and 636 s⁻² and travel after permission expired 1.86°, .81° and 1.50°. Expiry measures only include offers where it occurred in the two seconds. All four held descents per arm stayed unauthorized without movement after Ready or a memory update. Preparation is an additional simulated action before the hand enters. Neither an empty-space safety system nor a live implementation was tested.

## Audit and limits

CL801's original reset had a different prehistory for the first camera exposures. Some optical values changed with the extra settling interval. All first-drop commands and contacts matched. Maximum observed numerical discrepancy in measured joint degrees was below 7 × 10⁻¹⁵. A supplementary reset with identical preparation duration reproduced all original pair and fourth outcomes and had exactly the same initial traces as the two learning arms. We added it before final scoring. A scoring field for the Ready target initially conflicted with the existing movement summary. Final verification uses separate fields.

The first hit remains passive. No benefit on a new camera before any observation, verified physical transfer, real-time guarantee or table retention claim. No hardware change. About 324.05 Python CPU seconds for generation, added control and final audit excluding Node and earlier incomplete audits.

## Reproduce

Use the [CL775 environment](../cl775_launch_energy/README.md) and the committed source records from earlier studies. Run from the repository root.

```sh
python -m scripts.continual.learned_ready
python -m scripts.continual.learned_ready_score
python -m pytest -q tests/test_learned_ready.py
```
