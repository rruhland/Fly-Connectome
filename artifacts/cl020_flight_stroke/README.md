# CL020 · A better flight forecast did not save a return

[Plan](PROTOCOL.md) · [Fit and native test](../../scripts/continual/flight_stroke.py) · [Scorer](../../scripts/continual/stroke_report.py) · [Raw outcomes](native.json) · [Results](results.json)

**Stop adding a predicted crossing correction to this posture and clock.** The [CL019](../cl019_flight_memory/README.md) predictor reduced average held native error by over half. On the 20 low approaches the resulting direct commands changed every time, gained zero legal returns and displaced one. Even supplying the future camera crossing to the same correction provided no new win. This result concerns a particular movement and training target. A different stroke could still benefit from the forecast.

| Input | Touched | Legal | Legal including both shifts | Fast legal / 16 |
|---|---:|---:|---:|---:|
| TT2051 unchanged | 13 | 5 | 3 | 4 |
| CL019 carried | 13 | 4 | 2 | 4 |
| Frozen prior | 13 | 4 | 3 | 4 |
| Cold | 14 | 4 | 2 | 4 |
| Mismatched prior | 12 | 4 | 1 | 4 |
| Win feedback only | 13 | 4 | 3 | 4 |
| Drag estimate | 14 | 4 | 3 | 4 |
| Future camera crossing, diagnosis only | 13 | 4 | 2 | 4 |

The older readout already predicts the posture and clock using a camera key. We used the same 133 earlier teaching examples to ask how much an optical crossing error beyond that key's expectation should change the requested pose. The additional linear fit and original kernel are solved jointly. The largest allowed change was 0.08 rad on each joint or one control tick. The carried median absolute clock change was 0.14 ticks. The earlier learned ten-parameter stroke adjustment and direction of approach stayed fixed. The intervention lost 7517 leg 1 on the original ball. It also lost 15152 leg 2 on the lower stress ball.

This was a 20.05 CPU second simulation study of individual strokes on [TT2303](../tt2303_rapid_cuts/summary.json) historical prefixes. CL019 inputs followed the original observations, without re-running the earlier game after an intervention. Stress checks use identical commands after perturbing incoming height at commitment by ±1 mm. Native 480 Hz integration amplifies this disturbance around table contact, as [TT2218](../tt2210_wide_access/README.md) shows. These are separate tests of sensitivity. No streak or actual camera robustness claim.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional native regeneration
# .venv/bin/python -m scripts.continual.flight_stroke
.venv/bin/python -m scripts.continual.stroke_report
.venv/bin/python -m pytest -q tests/test_flight_stroke.py
```
