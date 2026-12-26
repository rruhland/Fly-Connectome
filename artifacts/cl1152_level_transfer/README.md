# CL1152 · Continuing to learn joint response gains pairs and loses longer runs

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/level_transfer.py) · [Replay](../../scripts/continual/level_transfer_score.py) · [Results](results.json)

Repeat [CL1148](../cl1148_roll_grip/README.md) with the same instantaneous blade cue. Isolate one table-derived component, the mapping from recent commands to measured joint response. Freeze it at the end of the initial preparation or keep fitting it online. Compare to learning from a generic motor prior. All three retain the remaining feedback and adaptation. This is a repeated panel with a shared bounce controller. It cannot measure zero-shot transfer of an entire skill.

| Motor memory | Active second | Pairs | Through fourth | All active | Later / 28 offers | Best run | Preparation flags / 36 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Table then frozen | 23 | 4 | 2 | 32 | 28 | 5 | 9 |
| Table then updating | 24 | 7 | 0 | 31 | 27 | 2 | 7 |
| Generic updating | 25 | 6 | 0 | 31 | 27 | 2 | 8 |

Each started 29 of 32, made four initial lifts, held on four non-releases and had median one. The two table players had identical initial preparation and first active command on all setups. Commands diverged one or two control ticks later. The replay reconstructs the joint response weights from prior measurements. The frozen variant made no updates on later offers.

Updating from table retained all frozen active seconds and pairs and added pairs on 114805, 114823 and 114831. It lost the third lift on 114802 and shortened 114825 from five to two. On that last offer the ball was 58 vs 47 mm from center by the third contact, despite similar upward blade speed of 242 vs 240 mm/s. The frozen variant still reached five with camera correction. The regression in CL1148 depends on the combination of viewpoint and motor history. Three frozen trajectories and one per updating player remained open at two seconds.

Matched rapid turns increased from 1.98 to 2.22/s with table updates. Jerk per speed fell from 692 to 678. Worst pre-drop travel in a 100 ms window increased from 2.80 to 4.70 mm. New preparation flag on 114822. Against generic updating, the table prior lost active second 114816 and gained pair 114805 for no net hits. Neither continued updating nor the prior has established a reliable overall benefit here. Preserve the two estimates for studying lateral error separately from upward response.

Run `python -m scripts.continual.native_batch level_transfer 0 1 2 3` then `python -m scripts.continual.level_transfer_score`. Generation 354.86 and replay 84.84 Python CPU seconds.
