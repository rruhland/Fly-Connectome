# CL073 · One observed bounce can reveal racket rotation

[Plan](PROTOCOL.md) · [Estimator](../../scripts/continual/impulse_roll.py) · [Per-impact errors](results.json) · [Return to table](../cl074_return_roll/README.md)

**The first bounce on an uncorrected blade gave the correct error direction in all 12 cases.** Even when the ball dropped, its outgoing motion supplied information about the tool. The last detection used was between control indices 18 and 21. Estimates required only wrist ball detections, camera calibration, encoder readings and an earlier optical arm model.

| Prior action and release group | Cases | Median absolute error before | After |
|---|---:|---:|---:|
| No correction, CL070 | 8 | .1200 rad | .0078 rad |
| Corrected, CL070 | 8 | .0000 rad | .0049 rad |
| No correction, CL072 | 4 | .1200 rad | .0083 rad |
| Nearest, CL072 | 4 | .0400 rad | .0038 rad |
| Scaled, CL072 | 4 | .0149 rad | .0007 rad |

The estimator fits two short flights from the first optical velocity reversal. It uses their intersection to estimate the contact time and the difference between the two velocity vectors to estimate the direction of the impulse. Its angle in the plane of the predicted blade normal and roll tangent gives a rotation estimate. This uses the TT1065 table body model and assumes the contact impulse mostly points along the normal. Tangential friction, spin, off-center contact and lens errors could all bias the result. No labels trained this estimator. Each release produces one new estimate stored for the same attachment. No outcome label or contact time is read by the estimator.

CL070 uses eight twisted assemblies across four releases, CL072 uses four other releases. Rows from the same underlying release are paired. On the eight already aligned CL070 drops, learning an angle made it less accurate, including one error over .02 rad. The two CL072 comparisons passed the angle test. [CL074](../cl074_return_roll/README.md) separately checks whether an update actually helps a different skill. Analysis took 3.92 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
.venv/bin/python -m scripts.continual.impulse_roll
.venv/bin/python -m pytest -q tests/test_impulse_roll.py
```
