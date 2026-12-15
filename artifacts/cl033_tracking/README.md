# CL033 · Transferring one tracking offset displaced existing returns

[Plan](PROTOCOL.md) · [Controller and trial](../../scripts/continual/tracking.py) · [Sequential replay](../../scripts/continual/tracking_score.py) · [Results](results.json)

Use a privileged training target from CL032, fixed across controls. The direct ramp takes its velocity from the optical body model's local response to a joint movement. The learner carries five mirrored reference offsets. Each update uses a single observed pre-contact encoder error from the played stroke. All 25 screened targets had an encoder sample at the specified tick. The other two higher arrivals count as failures in the later 16. Phase and target are teacher inputs. No deployment claim.

| Controller | Early legal / paired of 11 | Later legal / paired of 16 | Later median joint error norm in radians |
|---|---:|---:|---:|
| Carry | 2 / 1 | 5 / 2 | 0.210 |
| Wins only | 2 / 0 | 6 / 2 | 0.191 |
| Faults only | 2 / 1 | 3 / 2 | 0.211 |
| Freeze after 11 | 2 / 1 | 4 / 2 | 0.199 |
| Reset at switch | 2 / 1 | 4 / 1 | 0.200 |
| No correction | 3 / 1 | 4 / 1 | 0.196 |
| TT2032 ramp | 1 / 0 | 0 / 0 | 0.291 |

Tracking error is relative to the intended new drive, including when a different ramp is issued. Paired means legal under both ±1 mm height changes. Carry added one paired arrival and lost six versus TT2051 on the stand. Stop the global update. The unadjusted new drive reached 12 nominal face contacts versus three for the TT2032 ramp at the same targets. Large shoulder lifts were concentrated among misses. Check alternative postures for the same contact goal before investing in a larger update.

The instrumented run used 430 native evaluations and 17.94 CPU seconds. Reissuing each nominal stroke with pre-contact blade velocity instrumentation reproduced all earlier action and reward records exactly. The initial uninstrumented run took 15.83 CPU seconds.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.tracking
.venv/bin/python -m scripts.continual.tracking_score
.venv/bin/python -m pytest -q tests/test_tracking.py
```
