# CL1834 · Losing the next exposure cost 11 openings

Deliberately withhold the next exposure from the flight estimator following the first early size rejection on 18 [affected starts](../cl1831_flight_narrow/README.md). Both original camera views and the other observers remain. The new loss usually removes the second available position needed for another velocity estimate. All starts and preparations match. The first accepted velocity can arrive after the player has already stopped.

| 18 affected offers | Through 1 / 2 / 3 | Powers | Floors 45 / 50 mm | Rapid measured / issued |
|---|---:|---:|---:|---:|
| Ordinary | 18 / 7 / 5 | 30 | 28 / 27 | 12 / 16 |
| Narrow | 18 / 6 / 2 | 26 | 26 / 24 | 4 / 14 |
| Paired loss | 7 / 3 / 3 | 13 | 12 / 12 | 0 / 3 |

Two powers gained and 15 lost against narrow. Early stops cut motion duration. On all 68 offers, the respective totals were 102, 98 and 85. Measured normalized jerk for paired loss averaged 488.1 over 67 usable movements. One had no meaningful speed denominator. Keep its time, turns and play score. [Scoring and read times](../../scripts/continual/size_blackout_score.py) · [Grades](../cl1813_repeat_land/README.md)

Selection is made on the unmodified histories. Only the 18 with first rejection within five reads of activation ran under the additional fault. The three later-only rejections kept ordinary narrow sensing, as did the remaining 47 offers. The injection class should only be used on this roster. It masks the first active successor, with time eligibility enforced by roster selection. Each of the 18 new trajectories had its own rendered response and independent decision checks.

**Two clocks matter.** On the historical Desk traces, six of seven first later ordinary positions reached a read within 120 ms of the prior ordinary position's stamp. Only one had another adjacent ordinary point by then. Those are position timings alone. The simulation ingests a new sample before checking time since the last velocity. Thus more than 120 ms of age for the earlier stamp upon arrival does not imply the arm stopped on the preceding poll. See [CL1835](../cl1835_descent_span/README.md) for the test.

This fault targets simulated flight estimates. On the arm the oversized marks interrupted a separate phase observer. No physical motion was replayed or authorized. Main run 135.23 CPU seconds.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/size_blackout.py) · [Tests](../../tests/test_size_blackout.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.size_blackout 0 18 1
.venv/bin/python -m scripts.continual.size_blackout_score
.venv/bin/python -m pytest -q tests/test_size_blackout.py
```
