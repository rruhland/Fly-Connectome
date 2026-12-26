# CL1171 · Locate rapid reversals on the measured joints

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/turn_events.py) · [Results](results.json) · [Tests](../../tests/test_remount_play.py)

For each drop, start one exchange before the first change on a pitch axis and truncate the longer trajectory to the same number of active exchanges. Filter speeds at or below 3°/s. A rapid turn is a reversal within three exchanges of a preceding reversal on the same axis. Reproduce all per-axis measured counts and durations in the previous comparisons. Locate the nearest same-direction command turn in the current or preceding four exchanges. Mark proximity to an absolute joint limit when a command on the same axis reached 34 counts during the last four samples.

| Simulated player | Matched seconds | Issued rapid turns | Measured rapid turns | At or after second contact | With nearby command turn | Near limit |
|---|---:|---:|---:|---:|---:|---:|
| [CL1164](../cl1164_short_margin/README.md) wide | 21.97 | 195 | 36 | 33 | 29 | 26 |
| [CL1167](../cl1167_mount_reserve/README.md) grip | 21.97 | 213 | 40 | 38 | 35 | 27 |
| [CL1170](../cl1170_grip_switch/README.md) wide | 25.27 | 246 | 63 | 61 | 57 | 34 |
| CL1170 grip | 25.27 | 267 | 64 | 58 | 62 | 27 |

On the earlier panel the four extra measured events came from three more at the elbow and one at roll. The new remount panel showed one extra event overall. Pitch-axis changes dominate both. This comparison uses simulated joint motion, including motion that persists after a request. A nearby command reversal alone does not establish what caused a measured turn. The two clocks share an exchange index. A simultaneous write follows the encoder read and cannot have caused that reading. The recorded arm's flex remains uncertain.

Several early examples (116401 and 116402) showed a return toward the starting posture as the current predicted flight expired, followed by renewed motion toward a limit. [CL1173](../cl1173_quiet_gap/README.md) tests intervening only at that transition. Deferring every turn would risk losing repeated strokes.

Run `python -m scripts.continual.turn_events`. Python CPU time in results.json.
