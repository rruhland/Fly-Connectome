# CL143 · Every opening hit the racket, nearly half of earned shots missed

[Protocol](PROTOCOL.md) · [Full game reissue](../../scripts/continual/exit_capture.py) · [Forecast and audit](../../scripts/continual/exit_signal.py) · [Results](results.json)

Across the 80 original player starts, 63 opening serves were legal and all 80 touched the racket. Ten openings missed laterally. In contrast 47 of 103 earned shots never touched the racket. The modified player faces a different sequence after a change and appears separately. The one CL139 continuation serve was legal and appears outside these opening and earned counts.

| Stock arrivals | Legal | No touch | Backward | Short or net | Lateral | Long | Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL139 first | 40 | 0 | 1 | 1 | 4 | 2 | 0 |
| CL139 earned | 27 | 31 | 4 | 3 | 1 | 1 | 0 |
| CL140 first | 23 | 0 | 1 | 1 | 6 | 1 | 0 |
| CL140 earned | 13 | 16 | 4 | 1 | 0 | 1 | 1 |
| CL140 turn first | 25 | 0 | 1 | 0 | 3 | 2 | 1 |
| CL140 turn earned | 17 | 18 | 3 | 2 | 0 | 1 | 1 |

Estimate the unrestricted flight of a departing ball from the first recorded native separation, including measured drag and spin. The resulting in/out split agreed with every original award. Keep the native counts. These failure categories describe a likely flight and are available only to the evaluator. Edge-like contact within the final few millimeters of the face occurred on 8/17 and 4/16 contacted faults for the two stock groups, plus 1/68 and 2/36 legal strikes.

**The camera passed the median criterion and missed important individual errors.** The public estimator used the first reported outgoing position and velocity, approximate drag and no spin. On the two stock groups respectively it observed 68/68 and 36/36 legal departures, 11/17 and 11/16 contacted failures, and no complete misses. Median absolute lateral errors were 12 and 11 mm and depth errors 49 and 46 mm vs the estimated unrestricted flight. The 90th percentile depth errors were 359 and 408 mm. Only one of six long departures with positive landing depth was recognized. On 12320 the early reading even pointed to the wrong side. The turn player yielded 42/42 legal and 10/14 failed contact signals. [CL144](../cl144_wrist_grid/PROTOCOL.md) tests a delayed reading.

Reissued all 64 new CL140 games, preserving all placement and event hashes. Stored 142 cuts for native alternatives. Earlier CL139 provided 116 cuts. The initial summary failed to serialize a NumPy count, fixed by converting to a Python integer. Reissue 191.06 CPU seconds and scoring .87 seconds.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.exit_capture
.venv/bin/python -m scripts.continual.exit_signal
.venv/bin/python -m pytest -q tests/test_exit_signal.py
```
