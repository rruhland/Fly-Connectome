# CL159 · The arm can distinguish an overshoot from an undershoot

[Plan](PROTOCOL.md) · [Sensor](../../scripts/continual/signed_gap.py) · [Evaluator](../../scripts/continual/signed_gap_score.py) · [Results](results.json)

Every one of the 67 missed contacts had a reading from the two external camera tracks and the encoders. All 67 vertical signs and all 32 lateral signs above 25 mm were correct. The error here is the Euclidean distance between estimated and graded ball-minus-blade offsets in the lateral and vertical directions, in millimeters. Each entry gives median / 90th percentile.

| Original stock strokes | Count | Nearest packet | Interpolated entry or closest |
|---|---:|---:|---:|
| Development misses | 47 | 7.59 / 17.86 | 2.55 / 4.76 |
| Transfer misses | 20 | 5.39 / 16.70 | 2.88 / 17.43 |
| Development contacted faults | 16 | 7.51 / 13.85 | 2.17 / 7.03 |
| Transfer contacted faults | 7 | 6.83 / 9.30 | 2.44 / 4.73 |
| Development legal | 40 | 3.54 / 11.41 | 2.36 / 16.92 |
| Transfer legal | 25 | 3.39 / 13.46 | 2.53 / 13.40 |

The sensor uses the CL055 first optical registration and TT1065 joint-to-blade map. Between consecutive approaching samples it tests the interpolated gap at eighths of a control. It records first entry into a ball-radius neighborhood of the disk, otherwise the closest distance to the center. It flagged 81/88 real contacts and one false entry. It improved median precision but sometimes had larger tail errors on actual hits. Native approach fields are used only for verification. These are clean simulated tracks with one calibration.

**Control is the larger problem for low shots.** On 35 development misses above the blade, CL151 salvaged nine, switching the strike alone could salvage 11 and any preparation and strike could salvage 18. Of 16 corresponding transfer misses those counts were 3, 5 and 12. Across all 16 below the blade just two could be recovered, and neither survived both ±1 mm shifts. There were 22 stable alternatives on the 51 misses above. Hindsight on these histories cannot measure learning or live rally gains. The next test predicts the direction of a future error before choosing a motion.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.signed_gap
.venv/bin/python -m scripts.continual.signed_gap_score
.venv/bin/python -m pytest -q tests/test_signed_gap.py
```
