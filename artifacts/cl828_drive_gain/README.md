# CL828 · Reduced actuator response exposed a first-drop alignment problem

[Protocol](PROTOCOL.md) · [Motor and simulator](../../scripts/continual/drive_gain.cjs) · [Generation](../../scripts/continual/drive_gain.py) · [Audit](../../scripts/continual/drive_gain_score.py) · [Scores](results.json) · [Checks](../../tests/test_drive_gain.py)

**No repeatable within-drop learning advantage.** Twelve new simulated offers per condition, no preceding drop or pre-alignment. A pair requires both contacts two and three active. Through four also requires an active fourth. Active means a local upward paddle speed above 50 mm/s and rise of at least 45 mm. The first contact was passive. Height counts are active hits reaching 140–180 mm. Endpoints are censored at two seconds.

| Response and learner | Active second | Pairs | Through four | Active / in band | Speed °/s | Jerk / speed s⁻² | Reversals / moving s | After expiry ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Normalized, updating | 8 | 4 | 2 | 16 / 7 | 15.05 | 641 | 15.92 | 1.74 |
| Original, updating | 8 | 3 | 2 | 15 / 7 | 13.68 | 650 | 15.65 | 1.63 |
| Original, frozen | 9 | 3 | 2 | 16 / 5 | 12.70 | 653 | 14.67 | 1.43 |
| Original, zero filters | 7 | 2 | 2 | 15 / 5 | 14.18 | 657 | 15.31 | 1.30 |

Motion columns use simulated joint medians. Post-expiry travel depends on available duration. All missed 82805, none activated early or on the four held waits and all still had 82811 open. Median first actual motion occurred at 300 ms for the first three arms and 333 ms for the last. With original gain and updates, all eight tilted starts ended at the edge after hit two. The first impact already produced longitudinal velocity of +120 to +187 or −176 to −115 mm/s depending on tilt. This motivated testing a pre-drop visual reference.

## What changed

The [CL797](../cl797_flight_direction/README.md) plain direct controller includes the [CL761](../cl761_common_lift/README.md) joint response learner, gravity prior, nominal tool geometry and [CL758](../cl758_table_tool/README.md) filters learned by replaying table motions on a simulated empty desk. This is assisted simulation. The freeze only disables the within-drop pitch response fit. Zero filters removes the extra displacement filters while keeping current encoder updates and nominal geometry. Neither is a completely cold learner.

The simulator optionally restores the original CL696 gain inside the actuator, leaving the delivered reference unchanged for history and triggering the [CL753](../cl753_repeat_settling/README.md) perturbation on the unscaled reference. The fixed-command tests check both. Perturbation and ball restitution are associated on this roster. The response orientation also follows the first qualifying shoulder excursion. See [CL833](../cl833_fixed_direction/README.md) and [CL834](../cl834_crossed_desk/README.md) for separate controls.

Use the pinned Desk 65 object, Node and CL775 Python environment with OpenCV 4.12, one OpenBLAS, OpenMP and OpenCV thread per process. From the repository root set `PYTHONPATH=.:src`. Run `python -m scripts.continual.drive_gain` then `python -m scripts.continual.drive_gain_score`. About 188.52 Python CPU seconds excluding Node.
