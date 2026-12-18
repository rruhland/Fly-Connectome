# CL560 · Transfer replicated, extra online gains did not

[Protocol](PROTOCOL.md) · [New conditions](../../scripts/continual/body_retest.py) · [Verifier](../../scripts/continual/body_retest_score.py) · [Evidence](results.json) · [Switch back](../cl561_pooled_return/README.md) · [Timing](../cl562_mount_guard/README.md)

Four new simulated starts with previously used camera rigs, one new release per rig and opposite hidden roll within each pair. Body mass, damping, actuation, delay and ball physics vary between rigs. Six seconds maximum, no bounce training or memory carried across releases. All active arms share the learned optical map and table interaction coefficients, with a fixed initial image estimate of roll. Only the initial joint inverse and whether it updates change.

| Consecutive qualified flights | High −1.07° | High +1.07° | Shifted −.84° | Shifted +.84° | Total |
|---|---:|---:|---:|---:|---:|
| Practiced and updating | 7 | 14 | 18 | 13 | 52 |
| Practiced and frozen | 7 | 14 | 18 | 16 | 55 |
| Empty and updating | 6 | 7 | 7 | 5 | 25 |
| Stationary | 3 | 2 | 2 | 3 | 10 |

Joint practice gained on all four drops, +8 and +19 by rig, +16 after removing the best case. All first contacts were preserved. The update changed issued commands on three drops at ticks 124, 124 and 100, or about 2.07, 2.07 and 1.67 seconds. On the first it never crossed the quantized command threshold. Frozen retained three flights on the last case. Updating failed the CL558 replication. The prior carries 413,495 overlapping labels. It is worth testing whether much shorter public motion history predicts an actuator change before the current inverse changes any write.

| Time to termination in seconds | High − | High + | Shifted − | Shifted + |
|---|---:|---:|---:|---:|
| Practiced and updating | 3.23 drop | 5.72 drop | 6 cap | 4.92 drop |
| Practiced and frozen | 3.23 drop | 5.67 drop | 6 cap | 6 cap |
| Empty and updating | 2.33 drop | 2.53 drop | 2.78 drop | 4.08 rim or underside |
| Stationary | 1.33 drop | 1.07 drop | .95 rim or underside | 1.42 rim or underside |

Encoder separation from stationary before first contact led by 6.25, 39.58 and 27.08 ms and was undetectable on the last drop. Worst online motor p99 reached 23.1 ms under concurrent simulation. Every render loop missed real time. CL562 isolates motor time. There is no powered clearance. No outgoing target is supplied. The upright pose, crossing estimate and designed speed maintenance remain.

Run `python -m scripts.continual.native_batch body_retest 0 1 2 3` with CL524 settings, then `python -m scripts.continual.body_retest_score`. All sixteen native recordings passed event and masked controller replay. Primary, 321.54 CPU seconds including verification.
