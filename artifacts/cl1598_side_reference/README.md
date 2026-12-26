# CL1598 · A common side scale removed the command discrepancy

[Protocol](PROTOCOL.md) · [Projection](../../scripts/continual/side_reference.py) · [Verification](../../scripts/continual/side_reference_score.py) · [Results and pins](results.json.gz) · [Tests](../../tests/test_side_reference.py)

**The same 1,500 command vectors and measured positions recurred with the camera correction on and off.** The three releases with timing changes in [CL1594](../cl1594_size_play/README.md) now had matching forecasts to floating-point precision. There was no gain in bouncing. This is a paired simulation diagnostic on the same rooms where the discrepancy was found.

## What changed

The original observer uses five consecutive side detections with wrist support to measure the held ball radius. The simulated camera begins [correcting apparent size](../cl713_sensor_residual/README.md) after five consecutive side detections with a face, independently of wrist timing. The two windows need not end together. A moving image-size error can therefore change the supposedly static reference. [CL1582](../cl1582_chroma_speed/README.md) documents how large the difference can be near the low.

The candidate keeps the original stereo lock and every permission, packet acceptance, learning, stop and step rule. It also takes the first five centered, steady side detections within 200 ms. When the original stereo lock arrives, use their median radius for converting accepted positions and speeds into metric estimates. When those marks are unavailable the old reference remains. The candidate never constructs a new packet or moves the activation time.

On 154621 the first side ball lacked wrist support. Its five stable side marks ended one read earlier. The candidate reference was 23.421159 pixels. The original paired median was 23.421159 under correction and 23.438701 raw. Rescaling the accepted packet by 1.000749 on raw altered the estimate at the fourth active read from 5.173520 to 5.178206 exchanges. The elbow command returned to .9668° from .8789°. The camera-dependent response also changed the histories carried into later releases. These observations concern the full sessions and cannot identify the direct effect of one scalar on one release in isolation.

## Paired active checks

Use all four CL1546 stamp-locked sessions, four drops and one held control per session. Two active candidate runs per setup and the two existing calibrated / raw controls, including CL1594's unmodified player with the raw camera. Compare the three projected quantities through all reads, timing inputs, commands, and motion. Each arm delivered 746 usable packets. Check each from the images' recorded detections and a separate implementation of the steady side reference.

| Within-session comparison | Offers changing forecast | Offers changing command | Changed target vectors |
|---|---:|---:|---:|
| Original observer, calibrated to raw | 3 | 1 | 52 |
| Candidate observer, calibrated to raw | 0 | 0 | 0 |
| Calibrated, original to candidate | 2 | 0 | 0 |
| Raw, original to candidate | 4 | 1 | 52 |

For the size exchange under the candidate observer, 72 control reads had exact packet-value differences. The largest absolute position difference was below 6 × 10⁻¹⁷ m and speed difference below 1.3 × 10⁻¹⁵ m/s. Across 348 active choices the largest timing difference was 5.33 × 10⁻¹⁵ exchanges. Count a changed horizon above 10⁻⁷. No contact or stop differed.

All arms granted all 16 drops and none of the four holds. Each scored 54 ordinary contacts before expiry, nine consecutive powered hits counted after the first contact, four pairs, zero triples and median zero. First and second offers across the rooms contributed two and three powered hits. No gain, displacement or step violation. Over 11.60 matched seconds, candidate measured speed was 18.30°/s with nine rapid turns. Compared with raw and the old observer, issued rapid turns rose from 18 to 19 and measured jerk per speed from 504.01 to 504.19 s⁻². Compared with the calibrated original the movements matched.

This meets the registered sensitivity screen on this panel. The five-mark transition is a property of the simulation. The public Desk records do not reveal all the pre-activation frames or the true physical scale. Retain the original actor and the discrepancy as a check. No independent confirmation, real improvement or learning credit.

## Reproduction

The result stores four comparisons. In each, `zero` is the left arm of the comparison and `other` the right. The keys are `original`, `exchange`, `calibrated`, `uncorrected` in table order. Modified trajectories are lossless differences from the original calibrated archive with full trajectory hashes. The scorer also verifies each new arm's applied decisions and checks matched detector positions until the first issued difference.

Run with the same simulation environment and public recording object as CL1594. For a new render use a disposable checkout retaining the earlier studies and removing only this study's generated files. Run `scripts.continual.side_reference` before the scoring command with `--record`. Timing differences can affect source hashes. Generation consumed 162.90 CPU seconds including child processes, actor and packet checks 14.43, a second exact verification 16.56 and eight combined CL1594 / CL1598 tests 2.50. The earlier six-test run was 1.67. Inspection and development checks are excluded.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 3 .venv/bin/python -m scripts.continual.side_reference_score
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_size_play.py tests/test_side_reference.py
```
