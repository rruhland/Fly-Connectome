# CL084 · Estimate the hit location after a stroke

[Protocol](PROTOCOL.md) · [Public sensor](../../scripts/continual/face_entry.py) · [Native grading](../../scripts/continual/face_entry_score.py) · [Results](results.json)

**The sensor detected 26 of 28 contacts and no false contact on 13 misses.** Median absolute error in the estimated distance from the center in the plane of the blade was 1.53 mm across detections. On the same contacts, the closest observed sample gave 2.33 mm. This improves the post-action measurement on the two stand archives. The controller still needs a way to turn that feedback into better future movements.

| Archive | Detected / contacts | False / misses | Median projected error | Closest on same inputs |
|---|---:|---:|---:|---:|
| CL048 | 12/12 | 0/9 | 1.15 mm | 2.33 mm |
| CL064 | 14/16 | 0/4 | 1.66 mm | 2.83 mm |

The first-entry time was typically one eighth of a 60 Hz interval early. The estimate uses incoming public ball tracks and encoder positions, with the TT1065 optical body model and one initial CL055 stereo registration fixed across the two archives. Interpolate offset and blade orientation between adjacent controls in eighths. Look for the first time the estimated ball comes within a ball radius of the finite disk. Without interpolation the sensor detected 23 contacts. Never call a gap in the camera record a hit.

**Interpretation.** The target above is the in-plane distance of the ball center from the blade axis used by [CL083](../cl083_margin/README.md). The physical contact point can be closer to the center, particularly near the rim. Against that radius, median absolute error was 1.21 mm on 17 detected legal returns and 8.29 mm on nine detected faults. The detection gate passed on these known trajectories. This is a measurement after playing, using two external cameras. It does not establish generalization to new motions or real optics. [CL085](../cl085_table_impulse/README.md) applies it to a changed grip. Extraction took .32 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.face_entry
.venv/bin/python -m scripts.continual.face_entry_score
.venv/bin/python -m pytest -q tests/test_face_entry.py
```
