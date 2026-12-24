# CL751 · Longer runs repeated on four of 24 fresh starts

[Protocol](PROTOCOL.md) · [Starts](../../scripts/continual/shaft_repeat.py) · [Replay and scoring](../../scripts/continual/shaft_repeat_score.py) · [Results](results.json) · [Complete trajectories](../cl752_finish_repeat/README.md)

**The registered replication failed.** Both camera corrections reached eight consecutive active hits on the same four rigid releases (75105, 75109, 75119 and 75121). Neither managed eight on a flexible blade. Centering beat the original by 65 active contacts and still gained 38 after removing 75109. Against drift the gain of 16 became a loss of four without that release. Centering gained two pairs against each control, displaced no pairs and lost one previously active second against each. It lost one four-hit run relative to the original and one net against drift.

| At 12 seconds, 24 drops each | Active second | Second and third | Second through fourth | Zero active | Median best run | ≥4 / ≥8 | Best | Active | Within 140–180 mm | Open |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CL739 original | 16 | 10 | 7 | 6 | 1 | 6 / 0 | 7 | 50 | 11 | 0 |
| Corrected drift | 16 | 10 | 6 | 7 | 1 | 6 / 4 | 36 | 99 | 36 | 1 |
| Drift and position | 17 | 12 | 6 | 6 | 2 | 5 / 4 | 33 | 115 | 59 | 1 |

Every release was verified with zero unauthorized movement. Median verification, first changed reference and first measured movement of at least .17° took 167, 233 and 367 ms on the simulation clock. All first impacts were passive. An active hit requires upward surface speed above 50 mm/s and a following rise of at least 45 mm. The streak ends on a passive gap. None of the 72 starts was a waiting-only test. No physical latency, false-start rate or table result was measured.

| Median measured whole-arm motion | Reversals per moving second | Jerk / speed, s⁻² | Post-expiry path, ° | Terminal and near ready |
|---|---:|---:|---:|---:|
| Original | 16.71 | 691 | 1.16 | 6/24 |
| Drift | 17.69 | 694 | 1.45 | 5/24 |
| Center | 15.91 | 691 | 1.14 | 9/24 |

The movement comparison passed its relative limits. Path sums the lengths of successive five-axis angle changes starting at expiry. It excludes trials still active. Near ready requires all measured axes within .35° of the initial pose for the last five reads. These measures give no assurance that the motion would be smooth or safe on the real arm.

## Conditions and attribution

One fresh release per combination of two blades, two actuator configurations, two rolled camera conditions, and three [CL729](../cl729_recorded_motion/README.md) disturbance settings. Each controller faced every release from the same start and received its own subsequent frames. The actuator change also changes modeled flex frequency. Five of twelve flexible starts with centering and one of twelve rigid starts had no active hit. Releases differ between blades, so compare the same seeds under both response models before attributing the gap to flex.

All three use [CL749](../cl749_shaft_control/README.md) with the same supplied aiming and body assumptions. The motor learns from each command and encoder history during a drop. There is no carried bounce experience. The side correction estimates mixing of horizontal and vertical image displacement during the fall. Centering additionally assumes a .36 s flight. The stronger unassisted comparison is now corrected drift. No evidence here for an advantage of centering over that comparison, or for long-term memory. Stop this family of control variations.

Reissue the policy and collision path from all four archives. Use the CL711 environment and pinned public Desk 65 Git object. Generation took about 307.66 Python CPU seconds excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.shaft_repeat "$k"
done
python -m scripts.continual.shaft_repeat_score
python -m pytest -q tests/test_shaft_repeat.py
```
