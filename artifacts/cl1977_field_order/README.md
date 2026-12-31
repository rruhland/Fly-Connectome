# CL1977 · Starting in the recorded direction makes repeated returns harder

We retrained four policies from the same CL1975 rapid model in the same simulated rate envelope. The raised policies cannot go below their initial pitch reference in the direction of a dip. The smooth policies penalize jerk and fast reversals of the simulated measured shoulder, elbow and wrist plus changes of requested rate. They receive no privileged state at evaluation.

| All 384 new Desk drops | 1+ | 2+ | 3+ | 4+ | 2+ at 50 mm | Jerk / speed | Rapid turns/s | Later path, counts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CL1975 symmetric | 258 | 21 | 0 | 0 | 12 | 494 | 2.98 | .15 |
| CL1975 gentle | 221 | 22 | 0 | 0 | 13 | 506 | 2.67 | .08 |
| CL1975 rapid | 295 | 60 | 3 | 0 | 47 | 635 | 5.78 | .80 |
| Both directions | 291 | 63 | 7 | 3 | 45 | 642 | 6.12 | 3.50 |
| Raised only | 249 | 20 | 0 | 0 | 15 | 605 | 4.07 | .19 |
| Smooth, both | 313 | 34 | 1 | 0 | 28 | 522 | 3.57 | .13 |
| Smooth, raised only | 266 | 0 | 0 | 0 | 0 | 424 | 1.12 | .00 |

CL1975 counting and motion windows apply, including the 500 ms observation with unchanged targets at the end. Raising only cut pairs sharply. The smooth motor allowing both signs improved first returns but suffered on other families. For example just 36/128 quick cases reached one, versus 98 with CL1975 symmetric. Every unrestricted motor initially dipped in at least one joint, unlike the eight Reactive 8 real trajectories. All four retrained motors issued steps outside the CL1958 simulation envelope on every Desk attempt. There is no case for carrying the higher limits into the existing observer or onto hardware. The test used a delayed side proxy and assumed the inferred response when reversing. No hardware use, two-camera advancement or continual adaptation claim.

[Protocol](PROTOCOL.md) · [Results](test.json.gz) · [Code](../../scripts/continual/field_order.py) · [Tests](../../tests/test_field_order.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.field_order_train
.venv/bin/python -m scripts.continual.field_order_score
.venv/bin/python -m pytest -q tests/test_field_order.py
```
