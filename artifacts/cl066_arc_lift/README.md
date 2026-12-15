# CL066 · More blade height did little for stable returns

[Protocol](PROTOCOL.md) · [Movement](../../scripts/continual/arc_lift.py) · [Scoring](../../scripts/continual/arc_score.py) · [Results](results.json) · [Base comparison](../cl065_support/README.md)

Stop local posture corrections. On ten higher balls returned by the raised stand, copying those contact poses on the low stand requires more reach than the two links provide in the TT1065 optical model. Holding pan, radial position, total bend and roll fixed, the excess ranges from 21.5 to 40.5 mm with median 31.1 mm. This is a constraint on that particular posture and timing. It leaves other orientations and strokes open.

We shortened the reach through elbow flexion and adjusted pan, wrist flex and roll with a local linear model. The full version used earlier lag measured on 83 movements from disjoint launches, then moved the swing earlier by a median 0.98 controls. The low stand stayed fixed. We tested the 18 higher forecast arrivals in CL065 and left the 23 lower movements alone.

| Movement | Contact | Forward | Legal | Stable |
|---|---:|---:|---:|---:|
| Original | 8 | 4 | 3 | 0 |
| Elbow and opposite wrist flex | 9 | 6 | 4 | 1 |
| Spatial change only | 9 | 7 | 6 | 2 |
| Earlier without lag estimate | 9 | 7 | 4 | 1 |
| Earlier with estimate | 8 | 7 | 5 | 2 |
| Later with estimate | 9 | 9 | 7 | 2 |

At the same last complete reading before the earliest approach, the calibrated earlier movement lifted the blade on all 18 inputs by a median 38.1 mm and changed the normal by 5.24° (encoder estimates). It added three legal returns and displaced one. CL048 went from one to three legal, CL064 stayed at two. One extra return per panel survived both ±1 mm shifts, short of three in total. The reversed timing had more nominal wins but tied on stable wins. No new live runs, timing sweep or learning claim. The 166 native trials took 15.26 CPU seconds.

## Reproduction

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.arc_lift
.venv/bin/python -m scripts.continual.arc_score
.venv/bin/python -m pytest -q tests/test_arc_lift.py
```
