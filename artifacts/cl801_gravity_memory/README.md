# CL801 · Separate camera orientation from changing grips

[Protocol](PROTOCOL.md) · [Online estimator and simulations](../../scripts/continual/gravity_memory.py) · [Scoring](../../scripts/continual/gravity_memory_score.py) · [Results](results.json)

**Pass for simulation.** On four independent histories with different fixed cameras, use [CL800](../cl800_visual_level/README.md)'s two pooled moments only after verification and an observed positive velocity jump into a rise. Use those past observations with the current stationary blade image. The only learned state is the direction of apparent acceleration in that camera. Reacquire the blade angle each time. Every history provided evidence on the first experience. No tilt estimate at first use. One of 24 subsequent releases supplied no new curvature. Four held descents generated no permissions, writes or updates.

| Before release, 24 later offers | Mean absolute error ° | Worst ° | Within 1° |
|---|---:|---:|---:|
| Assume level | 1.67 | 2.50 | 8 |
| Image axis only | 6.70 | 11.18 | 0 |
| Last tool angle | 2.96 | 5.66 | 4 |
| Current blade with wrong camera memory | 13.50 | 15.67 | 0 |
| Include stationary and falling segments | .42 | 1.47 | 22 |
| Freeze after first experience | .56 | 1.15 | 22 |
| Continue learning from rebound arcs | .36 | .91 | 24 |
| Known camera roll, diagnostic | .18 | .42 | 24 |

Errors on −2.5°, zero and +2.5° were .44°, .34° and .30°. Mean errors on the four new rigs were .41°, .13°, .43° and .47°. On 20 changes in grip the average was .40°. The wrong-camera control exchanges paired histories at the same exposure count. The fixture roll was −9°, +3°, +11° or −4°, with changes to focal length and gripper camera mounting across histories. The camera stayed fixed within each. The original motor had nine active pairs and five through fourth in 28 releases, including one missed activation. [CL802](../cl802_learned_ready/README.md) tests the effect of acting on the estimate. No physical readiness or immediate first-drop calibration. About 99.87 Python CPU seconds excluding Node.

## Reproduce

Use the [CL775 environment](../cl775_launch_energy/README.md) and the committed source records from earlier studies. Run from the repository root.

```sh
python -m scripts.continual.gravity_memory
python -m scripts.continual.gravity_memory_score
python -m pytest -q tests/test_gravity_memory.py
```
