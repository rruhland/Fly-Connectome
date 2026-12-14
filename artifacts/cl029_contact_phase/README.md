# CL029 · Matching swing time did not restore returns

[Plan](PROTOCOL.md) · [Native replay](../../scripts/continual/contact_phase.py) · [Scoring](../../scripts/continual/contact_score.py) · [Contacts, wins and losses](results.json)

Tested one fixed body at a time. On the clamp, the public rule advances low swings. On the stand it delays higher swings. Movement clocks change by half or all of the estimated time for the incoming ball to cover the additional 130 mm. The unchanged stroke, half and full settings are tested on every shot. The public switch holds the unchanged action outside the target height range. The last column allows any of the three choices on every arrival in hindsight.

| Archive and fixture | Unchanged | Half correction | Full correction | Hindsight |
|---|---:|---:|---:|---:|
| Rapid 61, clamp | 16 / 10 | 14 / 9 | 13 / 7 | 19 / 13 |
| Rapid 61, stand | 38 / 35 | 38 / 34 | 37 / 32 | 40 / 37 |
| TT2052 142, clamp | 84 / 69 | 80 / 68 | 75 / 64 | 97 / 84 |
| TT2052 142, stand | 84 / 67 | 84 / 60 | 80 / 62 | 102 / 82 |

Each cell gives legal returns and those also legal under both ±1 mm shifts. Stock and stand original labels matched CL028 per arrival. Neither rule passed. Even hindsight would add only three stable rapid returns on the clamp or two on the stand. Stop tuning these clocks.

On 34 low rapid arrivals the median absolute difference in contact phase versus the unchanged stand fell from 1.75 to 0.18 ticks with full advance on the clamp. Contact count fell from 23 to 11 and front face hits fell from six to two. Median radius at contact was 91 mm on the adjusted clamp versus 48 mm on the unchanged stand. On 83 higher TT2052 shots the full stand delay reduced the phase gap versus the unchanged clamp from 2.00 to 0.31 ticks. Front face hits fell from 60 to 49. These phase comparisons condition on both making contact, so different samples can contribute. The face convention in TT2161 uses the center of the ball projected just before impact and the nominal 76 mm blade radius.

These were 2,524 isolated 480 Hz native trials in 67.95 CPU seconds. No online updates. Reuse the CL028 archived optical onsets. Follow CL026's clearance and scope limits.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.contact_phase
.venv/bin/python -m scripts.continual.contact_score
.venv/bin/python -m pytest -q tests/test_contact_phase.py
```
