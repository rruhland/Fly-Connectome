# CL076 · Earlier targets covered eight additional shallow replies

[Protocol](PROTOCOL.md) · [Teacher](../../scripts/continual/earned_access.py) · [Audit](../../scripts/continual/earned_access_score.py) · [Results](results.json) · [Trials](motions.npz)

**The arm had more options on both past game archives.** A privileged teacher found stable movements for 11 of 27 shallow replies, including the three original stable successes and four extra on each archive. All eight additions had at least one movement aimed a full 60 Hz control step or more before the original closest approach or impact. This measures planned time. The actual impact can move.

| Available stable returns | Inputs | TT2051 | Earlier | Within a tick | Later | Any teacher |
|---|---:|---:|---:|---:|---:|---:|
| All | 41 | 15 | 24 | 19 | 11 | 25 |
| CL048 | 21 | 8 | 12 | 9 | 7 | 12 |
| CL064 | 20 | 7 | 12 | 10 | 4 | 13 |
| Deep | 14 | 12 | 13 | 12 | 8 | 14 |
| Shallow | 27 | 3 | 11 | 7 | 3 | 11 |
| Shallow and higher | 16 | 0 | 5 | 2 | 0 | 5 |
| Shallow and lower | 11 | 3 | 6 | 5 | 1 | 6 |

A stable return was legal on the original trial and with both 1 mm vertical perturbations at commitment. The other time groups recovered one deep original lost by the earlier group. None of the ten new stable opportunities overall required extending the search beyond the earlier group. Without perturbations the union rose to 33 legal vs 18 original, including four new wins exclusive to the extension.

**Limits.** The [41 earned states](../cl065_support/README.md) predate the CL075 tool change. The original stand, untwisted 92 mm tool and incoming states were fixed. Shallow means less than 1.10 m from the net and higher means a public forecast over 1.04 m. The teacher used the actual future flight and native labels to find alternatives in hindsight. No public controller selected them. Two inputs lacked any screened choice. Failure here cannot establish impossibility.

The screen evaluated 702 movements plus 536 rechecks in 46.92 CPU seconds. [CL077](../cl077_cross_drive/README.md) tests transfer between these archives.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional native regeneration changes timing metadata
# .venv/bin/python -m scripts.continual.earned_access
.venv/bin/python -m scripts.continual.earned_access_score
.venv/bin/python -m pytest -q tests/test_earned_access.py
```
