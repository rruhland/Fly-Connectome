# TT1930–33 · Learning complete strokes from successful movements

TT1930 retains 3,377 successful TT905 and TT1155 reference paths after excluding TT1741 launches and release fingerprints. It mirrors the wings and aligns paths by the time to a fixed plane estimated from the camera at control six. TT1931 fits a local linear curve from 120 nearby movements using camera and joint observations. A native teacher tests 64 paired adjustments spanning the full curve. Only the first 46 rapid arrivals inform which adjustments to use. The direct controller can select a curve from the earlier reward table without rollout or backpropagation.

| Historical fast wings | Prior | Local linear | Local average | Teacher with warning |
|---|---:|---:|---:|---:|
| TT1741 earlier 46 | 15 | 17 | — | training |
| TT1741 later 39 | 14 | 20 | 10 | 16 |
| TT1745 independent 5 | 2 | 1 | 2 | — |

The primary teacher policy saved four returns and displaced two on the later 39. It failed the limit of one loss and fell below shuffled choices. TT1932 held the warning fixed for 37 interventions. The conditional choice earned 16, shuffled 17 and reversed 11. At least one adjustment recovered 21 of 25 faults, but the median fault had just six successful adjustments among 128.

The unadjusted local linear policy saved six with no losses on the later 39, a secondary finding. TT1933 tested that policy unchanged on all five disjoint TT1745 fast wings. It lost one and saved none. These are isolated native continuations from archived arrivals. The evidence does not support promotion to live play.

## Reproduction

Run from the repository root with the project environment, EGL, one BLAS and OpenMP thread, and CPU 2. The design commands expect new output directories. For existing artifacts use the verification command alone.

```sh
.venv/bin/python -c 'import sys; sys.setrecursionlimit(4000); from scripts.experimental import tt1930_phase_bank as b; b.build()'
.venv/bin/python -m scripts.experimental.tt1931_phase_transfer design run
.venv/bin/python -m scripts.experimental.tt1932_phase_audit
.venv/bin/python -m scripts.experimental.tt1933_phase_check design run
.venv/bin/python -m pytest -q tests/test_tt1931_phase_transfer.py
```
