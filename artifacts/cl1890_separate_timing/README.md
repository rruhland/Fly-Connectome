# CL1890 · Can independent joint timing rescue weak returns?

No additional pairs survived timing shifts compared with the earlier [CL1885](../cl1885_short_lift/README.md) synchronized stress. Simulating the incoming energy of an extra 80 mm of fall changed the results considerably. The [responsive camera check](../cl1891_release_coverage/README.md) tests where that analogy breaks down.

## Mechanical search

Use the 22 moving offers in [CL1884](../cl1884_short_flight/README.md). The other two remain zeros. Give an evaluator ten rounds of 64 timing and direction samples per moving offer for the three pitch joints. Start at activation. Retain pan, roll, rate, braking, age, travel, permission, exposure sequence and expiry. Try ±8 counts of requested rate with up to three reversals and zero requested rate from read 19 on. After filtering duplicates, perturb candidates that scored well on the weakest of the first one, two or three eligible strikes. Recheck the five best for each score and the unchanged movement at all 13 shifts within ±10 ms. Hindsight on known drops, fixed frames, no new feedback. A finite search can miss good schedules. In particular CL1885 tried more synchronized timings systematically.

| Test | Opening | Pair | Robust opening / pair | Robust at 50 mm |
|---|---:|---:|---:|---:|
| Common timing | 11 | 4 | 10 / 2 | 8 / 2 |
| Independent | 11 | 3 | 11 / 3 | 8 / 2 |
| Independent with extra energy | 14 | 7 | 13 / 6 | 12 / 5 |

Power requires upward paddle speed over 50 mm/s and rise at least 45 mm after the initial encounter and before expiry. Robust counts require the same schedule to succeed at every shift. No triple. Original movement gave eight openings and one pair. Adding just the energy gave twelve openings and two pairs. The change increases incoming vertical speed according to gravity and adjusts initial height to preserve the ball's position and timing on first arrival with the original movement. Confirmed radius, time and collision height. This intervention does not simulate the longer descent, its imagery or a changed permission time.

The weakest seven active openings reached at most 31.9 mm with independent timing. Only 188406 of those seven cleared both criteria with more energy. Independent reversal timing alone is a poor next fit for this regime.

## Cost of selecting by hindsight

For each offer choose the highest minimum power count, break ties by the 50 mm floor then nominal powers, keep the reference first when still tied. Across five axes, measured / issued rapid turns were 7 / 6 with original motion, 17 / 17 together, 13 / 12 independent and 12 / 13 with energy. Measured speeds were 19.81 / 20.24 / 20.68 / 20.26 degrees per second and jerk per speed 439 / 463 / 432 / 446 respectively. Mean complete 500 ms travel increased from .219° to .321 / .354 / .308°. No player change. CPU 10.78 s.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/separate_timing.py) · [Tests](../../tests/test_separate_timing.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.separate_timing
.venv/bin/python -m pytest -q tests/test_separate_timing.py
```
