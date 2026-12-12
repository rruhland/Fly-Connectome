# TT1672 · Does the shoulder delay learned at the table transfer to a first bounce?

**Keep the original delay estimate.** A table-only correction reduced absolute first-rise error on two of eight new matched releases, tied four and increased error on two. All three players overshot the 120 mm target on every drop.

| Timing rule | Delay used | Mean absolute error |
|---|---:|---:|
| Original TT1069 multi-joint estimate | 48.04 ms | 32.77 mm |
| Apply shoulder discrepancy | 41.03 ms | 33.15 mm |
| Substitute measured shoulder delay | 16.44 ms | 37.79 mm |

On the [table calibration](../tt1671_early_clock/README.md), a 3.2 Hz sinusoidal shoulder motion lagged its reference by 16.44 ms, while TT1069 predicted 23.45 ms for that shoulder. The primary comparison applies the −7.01 ms difference to the predicted response of the multi-joint movement that raises the paddle. The auxiliary player uses the measured shoulder delay directly. Neither comparison supports carrying this estimate into the multi-joint stroke. The correction changed commands on every release but four first rises were identical.

All 24 first contacts earned a flight. Each player started from the same TT1290 table history with no bounce updates. Feedback used the corrected wrist and left cameras, joints and references. The evaluator kept the TT1570 actuator and nominal contact settings, added gusts and reissued 32 commands per run to check motion, forces, flight and clearance. The review regenerated commands from public observations and checked the common prefix. The visual task, ready pose and controller are supplied. The learned delay comes solely from earlier TT1623 table prefixes.

[Plan](protocol.json) · [Outcomes](summary.json) · [Runner](../../scripts/experimental/tt1672_delay_transfer.py) · [Checks](../../tests/test_tt1670_new_approach.py)

From the repository root with the saved protocols and CPU 3 available, reproduce the series with

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1670_new_approach run 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1670_new_approach report
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1671_early_clock report
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1672_delay_transfer run 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1672_delay_transfer report
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1673_clock_inputs
taskset -c 3 .venv/bin/python -m pytest -q tests/test_tt1670_new_approach.py
```
