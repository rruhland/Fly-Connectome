# CL105 · An impulse bias is real, a fixed correction falls short

[Protocol](PROTOCOL.md) · [Native test](../../scripts/continual/exit_speed.py) · [Recount](../../scripts/continual/exit_speed_score.py) · [Results](results.json)

An independent review identified a systematic overestimate in the teacher's impulse equation. In [CL089](../cl089_switched_access/README.md) all 224 interior shallow contacts across 20 arrivals had lower forward exit speed than estimated using the actual pre-impact motion. Median forward error was −.410 m/s and the residual along the blade normal was −.367 m/s. This motivated a single +.20 m/s speed request at the teacher's gain of 1.935.

We changed the joint rates on all 763 ordinary-timing shallow proposals from [CL104](../cl104_advance/README.md) on different launches. The target pose and time stayed fixed. Each arrival's first ordinary action was repeated and checked. Of 232 pairs making interior contact both ways, the median achieved normal speed increase was .070 m/s and forward exit rose .080 m/s. Forward changes ranged from −.172 to +.333 m/s between the 10th and 90th percentiles.

| Measure | Original actions | Faster actions | Gained | Lost | Arrivals with an option of 35 |
|---|---:|---:|---:|---:|---:|
| Contact | 264 | 261 | 0 | 3 | 23 → 23 |
| Legal | 124 | 131 | 22 | 15 | 20 → 20 |
| Nominal and both endpoints | 57 | 59 | 12 | 10 | 16 → 17 |
| All nine | 47 | 53 | 11 | 5 | 14 → 15 |

**Stop the scalar adjustment.** The one additional reliable arrival was #2 on CL098, already solved reliably by TT2051. CL101 stayed at nine. The required gain was two. These are teacher probes with privileged geometry and fixed actions through the shifts. The 1,379 evaluations of changed actions plus the ordinary rechecks took 115.31 CPU seconds.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.exit_speed
.venv/bin/python -m scripts.continual.exit_speed_score
.venv/bin/python -m pytest -q tests/test_exit_speed.py
```
