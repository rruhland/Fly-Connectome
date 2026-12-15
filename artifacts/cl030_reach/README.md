# CL030 · A higher reference under load

[Protocol](PROTOCOL.md) · [Movement](../../scripts/continual/reach.py) · [Evaluator](../../scripts/continual/reach_score.py) · [Displacements and losses](results.json)

The least-squares step from the TT1065 optical body model predicted median 58.27 mm extra height at the movement center with unchanged pitch. The loaded paddle rose 31.47 mm at contact on 69 of 110 higher shots where both original and raised strokes hit. The median normal elevation increased 4.14 degrees, and forward speed fell 0.07 m/s. With CL029's full delay the measured rise was 29.96 mm on 58 common hits, again with a 4.04 degree change. Position tracking, different contact times and different survivors matter. These numbers cannot isolate tracking error.

| Stand only | Original | Raised | Full delay | Raised with delay |
|---|---:|---:|---:|---:|
| Rapid higher 27 | 8 / 8 | 6 / 6 | 7 / 5 | 5 / 3 |
| TT2052 higher 83 | 46 / 35 | 46 / 35 | 42 / 30 | 44 / 36 |
| Rapid low 34 | 30 / 27 | 21 / 16 | 27 / 23 | 19 / 17 |
| TT2052 low 59 | 38 / 32 | 30 / 23 | 44 / 36 | 36 / 28 |

Counts give legal and also legal under both ±1 mm changes. Reused timing-matched CL029 controls per arrival. Raising the stroke lost two paired higher returns on the rapid panel with or without delay. Stop this correction. The independent reviewer suggested testing whether the timing and spatial errors interact before learning a reach amplitude. Neither condition met the learning gate. The 820 additional native trials took 32.62 CPU seconds. Same recorded onsets and limitations as CL028.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.reach
.venv/bin/python -m scripts.continual.reach_score
.venv/bin/python -m pytest -q tests/test_reach.py
```
