# CL446 · Mount survey transferred to side cameras with slower joint exchange

[Plan](PROTOCOL.md) · [Trials](../../scripts/continual/view_transfer.py) · [Survey](../cl445_mount_view/README.md) · [Audit](../../scripts/continual/reciprocal_score.py)

Repeat CL445 with new angles, other outside cameras, and CL435 regular 30 Hz exchanges of quantized joint positions. Keep the 60 Hz internal controller, 30 Hz image pairs and elevated load. All start with the same table-only motor. Stars indicate active at the three-second cap. Score breaks on the first unqualified contact. Peak is the largest 50 ms encoder speed on any joint.

| Change and camera | Estimated | Surveyed | Uncorrected | Hold | Surveyed peak | Maximum horizontal impact radius |
|---|---:|---:|---:|---:|---:|---:|
| −2°, elevated | −2.00° | 8* | 3 | 2 | 15.8°/s | 55.7 mm |
| −2°, right | −2.25° | 9* | 4 | 2 | 28.0°/s | 30.9 mm |
| +4°, elevated | +4.25° | 5 | 1 | 1 | 47.9°/s | 73.8 mm |
| +4°, left | +4.50° | 9* | 1 | 1 | 63.2°/s | 78.5 mm |

**Keep for simulated preflight.** Every measured angle was within 0.5° of the native normal and every surveyed run beat both controls. Clearances passed. There were two physical variations across four deterministic runs. The two outside views of the same mount share its release. The wrist extrinsics assume perfect capture-time joint knowledge despite sparse motor feedback. Do not infer performance under real camera skew or uncertain calibration. Horizontal ball-center separation can exceed the blade radius under tilt and edge contact. Neither direction of the 4° tests provides a large edge margin.

The survey assumes a registered, centered pinhole, a visible red face, known thickness and circular outline, and rigid rotation about the modeled handle. No observed slip, handle displacement, deformation, tip weight shift, camera obstruction or loss of grip has been addressed. The simulator's 55°/s intended rate bound did not prevent faster measured motion. See the [bench checklist](../so101_first_drop/REAL_TRIAL.md).

With CL432 settings run `python -m scripts.continual.native_batch view_transfer 0 1 2 3`. Use CL442 scoring. Primary, 132.65 CPU seconds.
