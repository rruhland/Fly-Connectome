# CL022 · One observed joint movement recovered seven returns

[Plan](PROTOCOL.md) · [Matched native capture](../../scripts/continual/latency_capture.py) · [Estimator and sequential replay](../../scripts/continual/latency_memory.py) · [Sources](cases.json) · [All decisions](results.json)

The arm can detect a one-frame actuation delay after issuing the first command and still change the stroke in time. The fitted response model chose the correct timing on 130/142 approaches. Across the two streams it earned 84 legal returns vs 77 without intervention, gaining eight and displacing one. Six of the net seven additions came on the 70 fast arrivals. Carrying the previous arrival's estimate changed no awards compared with resetting and reacting. Always advancing the stroke scored 84 too, with different gains and losses.

| Clock | First 87 | Last 55 | Pooled | Delayed block only | Return to nominal |
|---|---:|---:|---:|---:|---:|
| Leave unchanged | 48 | 29 | 77 | 36 | 21 |
| Always early | 54 | 30 | 84 | 44 | 19 |
| Immediate response alone | 53 | 31 | 84 | 43 | 21 |
| Carry and react | 53 | 31 | 84 | 43 | 21 |
| Previous estimate only | 52 | 30 | 82 | 42 | 20 |
| Informed timing | 53 | 32 | 85 | 44 | 21 |
| Original game timing without delay | 54 | 30 | 84 | 43 | 21 |

In the final nominal blocks, reacting kept every original win and displaced none. Always early gained two but displaced four. These are matched awards on historical arrivals, independent of the following shot. The observed response is used after one 60 Hz command. The learner fits five small ridge regressions on 133 earlier approaches and predicts the next measured joint increment assuming the command arrived or was held. On each new approach it chooses the explanation with smaller prediction error. Corrections use an existing TT2051 timing variant. The first actions of those two variants are exactly equal on all 275 arrivals, verified directly, and switching clocks after one observation reproduced every corresponding full-clock award. This explains the tie with reset, the opposite-history control and restricted memory updates. The 399 motor practice examples include 133 identical pairs of first commands plus 133 held commands.

This simulated switch delays stroke command delivery at commitment by one 60 Hz tick with an empty initial queue. Preceding recovery, images, and body state come from the original prefix. It does not model continuous communication lag or noisy real encoders. We enumerated both outcomes of every decision in the referee, then scored each controller using just its own observation and award at each arrival. Training and the two evaluation streams used 36, 36 and 23 disjoint launches. Source TT2050 had 71 further selector examples excluded from motor training before simulation. All 133 TT2051 motion labels and 284 TT2052 baseline and advanced labels were reproduced. Native capture took 50.57 CPU seconds. The initial hold on a delayed trial pushes the final requested command beyond the 32-control stroke window.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional native regeneration
# .venv/bin/python -m scripts.continual.latency_capture
.venv/bin/python -m scripts.continual.latency_memory
.venv/bin/python -m pytest -q tests/test_latency_memory.py
```
