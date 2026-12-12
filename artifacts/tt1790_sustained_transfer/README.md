# TT1790–91 · Sustained paddle bounces under changed dynamics

**The combined TT1750 player missed the ten-flight goal on one of two fresh releases.** On C both players using a wider stroke range stayed airborne until the 4.5 s cutoff. On D the new table estimate produced an earlier rim strike. This pilot gives no evidence that the new estimate extends survival.

| Frozen player | C flights and endpoint | D flights and endpoint |
|---|---|---|
| Original game estimate, −0.04 m/s floor | 9, hit handle | 7, hit table |
| Game estimate, −0.38 m/s floor | 13, capped | 7, hit table |
| TT1750 table estimate, −0.38 m/s floor | 14, capped | 5, hit rim |

Capped counts are lower bounds. A faster bounce cycle can fit more flights into the same time. On C, the two wide-range players averaged 20.36 mm and 21.81 mm absolute error from the 120 mm goal over their first ten rises, respectively. No other player and release pair completed ten. On D the two controls issued identical commands. The table estimate reduced mean error over their first five shared flights from 35.78 to 26.69 mm, yet failed sooner. The shared window is descriptive.

## What ended the runs

On D the TT1750 ball increasingly missed the paddle center along the table. Signed world y offsets at successive contacts were −9, 15, 52, 65, 68 and 84 mm. The sixth collision had surface alignment 0.891, below the 0.95 threshold. The controller received a ball estimate every tick after the six initial empty packets. This rules out missing observations for that strike, but does not establish optical accuracy. A [matched perturbation](../tt1792_drift_controls/README.md) implicates wind in the drift.

## Procedure

The [plan](protocol.json) fixed the two new synthetic profiles, seeds, three players and horizon before the six simulations. Each profile had one distinct fresh release, matched across arms. Profile and release effects cannot be separated across C and D. Both change mass, contact properties, actuation and gusts. No bounce training or parameter updates. Each run starts from the same TT1290 table state, using public observations from the corrected wrist and external left cameras and robot sensors. TT1750 uses the [TT1711](../tt1750_changed_contact/README.md) contact-spanning table estimate 0.822 versus the original 0.770. The speed floor affects the requested normal stroke without changing motor limits.

The [runner](../../scripts/experimental/tt1790_sustained_transfer.py) reissues commands independently to check native credits, force and motor digests and clearance. The [audit](../../scripts/experimental/tt1791_sustained_audit.py) reconstructs every action from the public packets, checks identical release and matching observations through the first differing action against the wide game control, and counts only consecutive awards from contact one. All 55 awarded flights in the six primary runs were consecutive. See [results](summary.json) for the individual receipts and errors.

From the repository root, using the saved plans and CPU 3, reproduce both studies with

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1790_sustained_transfer run 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1792_drift_controls run 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1791_sustained_audit
taskset -c 3 .venv/bin/python -m pytest -q tests/test_tt1790_sustained_transfer.py
```
