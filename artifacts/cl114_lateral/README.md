# CL114 · A better lateral fit lost reliable returns

[Plan](PROTOCOL.md) · [Coordinate intervention](../../scripts/continual/lateral.py) · [Scorer](../../scripts/continual/lateral_score.py) · [Changes per input](results.json)

The CL063 mirrored optical key projects to positive x. Its paired demonstration aims at negative x. The [CL079](../cl079_face_map/README.md) regression learned a substantial correction from this projection to the pose. We reflected the lateral projection including the projected travel before fitting and prediction. The donor, key, reference clock, rates, desired face and bounds remained identical. With each practice launch left out and the demonstrated depth supplied, lateral error on 61 practice examples fell from 24.57 to 13.67 mm. Mean center error fell from 33.67 to 25.65 mm.

On 18 higher arrivals from separate games, steering toward this prediction changed the desired lateral position by a median 14.79 mm. The comparison reproduced the original [CL082](../cl082_contact_band/README.md) outcomes across nine height shifts.

| Nominal and sensitivity measures | Original fit | Aligned fit |
|---|---:|---:|
| Legal | 11 | 10 |
| Legal at nominal and both endpoints | 5 | 2 |
| Legal at all nine | 2 | 0 |
| Awards in 72 CL048 trials | 36 | 37 |
| Awards in 90 CL064 trials | 55 | 44 |

**Keep the historical controller unchanged.** The result separates fit at a demonstrated depth from reaching and returning a new ball at a borrowed depth. It does not identify which effect of the changed movement caused the losses. The original nominal ball was above the blade center on 16/18 encounters at the recorded approach, motivating [CL115](../cl115_vertical_drive/README.md). The vertical measurement is a referee diagnostic only. The run used 324 native trials and 16.48 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional regeneration changes file hashes
# .venv/bin/python -m scripts.continual.lateral
.venv/bin/python -m scripts.continual.lateral_score
.venv/bin/python -m pytest -q tests/test_lateral.py
```
