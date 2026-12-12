# TT1810 · Short net deflections

Both known TT1366 misses proved physically recoverable in native replay. The original scores and default partner are unchanged.

| Source | Net clips | Original failure | Native reply | Reach from actual departure |
| --- | ---: | --- | --- | --- |
| TT1745 prior 4415 | 2 | The first deflection slowed forward motion to 0.190 m/s, below the 0.20 forecast cutoff. The second bounce was only 0.223 m beyond the net. | Strike at 2.473 s, legal bounce at 2.867 s | TT261, x −0.153 m |
| TT1543 fixed 8721 | 1 | TT467 found 16 native bounces and no timed support. | Strike at 7.179 s, legal bounce at 7.642 s | TT256, x +0.289 m |

Each baseline passed TT1188 replay. After an uncommitted stage-one search, the separate far partner forecast up to 1.8 s of isolated native motion from the current state. It allowed slow forward travel and sampled short strikes above the table. Per attempt, the search tested 7,168 physical proposals and verified at most 80 approaches using the ordinary TT29 drive, clearance checks, TT1220 guard and timed stock certificates. It kept the existing target draw, screened near the interior for feasible trajectories, then minimized lateral distance to the drawn target among certified replies. Neither requested brush nor exact target attainment was required in this defensive fallback.

The first 17 and 45 events respectively matched through table separation following the last legal player award. Both contacts occurred within the recorded joint commands. After those tapes ended, 16 and 18 neutral commands respectively let the referee observe the partner bounce. The diagnostic ends there. It measures neither further player performance nor general reliability. The search was tuned on these two examples, including the interior screen after the original ranking found no certified reply on 8721. The final searches cost 1.35 and 0.94 CPU seconds, respectively.

Run from the repository root with one worker.

```sh
PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 taskset -c 1 .venv/bin/python -m scripts.experimental.tt1810_net_cord
.venv/bin/python -m pytest -q tests/test_tt1810_net_cord.py
```
