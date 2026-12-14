# CL017 · First drops with the compact gripper camera

[Protocol](protocol.json) · [All outcomes](results.json) · [Native runner](../../scripts/continual/compact_switch.py) · [Scoring](../../scripts/continual/switch_report.py)

**Updates kept the ball in play. The ramp improved initial height on native physics.** On four new simulated releases the wrist-only controller with a gradual first movement and within-drop learning made 13 consecutive flights on each. With simultaneous changes in dynamics it made 13, 14, 14 and 13. All eight were still active at 4.5 seconds. The 50 ms control also lasted on all eight, with identical counts. With the same ramp but adaptation blocked, only one survived to cutoff.

| First movement | Native counts | Native error | Combined shifts | Shifted error |
|---|---|---:|---|---:|
| Table lead | 13, 13, 13, 4 | 29.50 mm | 13, 14, 14, 3 | 14.40 mm |
| Fixed 50 ms | 13, 13, 13, 13 | 22.09 mm | 13, 14, 14, 13 | 14.75 mm |
| Ramp then table lead | 13, 13, 13, 13 | **10.56 mm** | 13, 14, 14, 13 | **13.21 mm** |
| Same ramp, adaptation blocked | 12, 8, 13, 10 | 10.56 mm | 11, 10, 11, 9 | 13.21 mm |

Error is the mean absolute difference between first rise and 120 mm. The native panel passed both first-height comparisons. Under combined changes the gain fell below the required 20% against each active control. **Do not promote the ramp on these data.** The within-drop comparison separately passed its ten-flight criterion by one additional run on each panel. The comparison blocks the updates for tilt, acceleration and height response together. It cannot identify which mattered individually. The table-derived lead alone lost one native and one shifted drop, both on the same starting release.

The controller received only the 384 × 288 compact wrist camera detections, public arm measurements and reference targets, with the supplied surveyed geometry and ball size. Each of the four seeds was crossed with its own combined change in gravity, ball and paddle mass, servo gain and either aerodynamic drag or contact parameters. The eight conditions share four initial releases. All 32 trials started without any bounce experience. The bounce objective and control law were provided. The [CL016](../cl016_velocity_feedback/README.md) ramp changes the initial vertical rate. Its optional online motor compensation was excluded. Timing after that movement uses the [TT1970](../tt1970_wrist_chain/README.md) table-derived model. This demonstrates a contribution from within-drop adaptation under these conditions. It does not establish use of earlier bounce experience, benefit over simple timing from table learning, or physical transfer.

All 7,832 commands were reconstructed and independently replayed with native dynamics. The ramp and blocked roles had identical first contacts. Their first different command occurred at indices 23–26. Minimum modeled clearance exceeded 2.50 mm. Nine drops ended physically. [CL018](../cl018_compact_endurance/PROTOCOL.md) extends the same trials without resetting.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional reissue, or recapture in a clean output tree
# for core in 0 1 2 3; do .venv/bin/python -m scripts.continual.compact_switch "$core" & done
# wait
.venv/bin/python -m scripts.continual.switch_report
.venv/bin/python -m pytest -q tests/test_compact_switch.py
```
