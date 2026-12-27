# CL1856 · Reward both rebounds across a range of heights

**One additional powered pair over point training, tied with ordinary.** A narrow gain in practice carried through to one previously examined development release. The CL1855 screen used the 45 mm timing minimum. The new survival candidate passed that screen and fell below ordinary on the additional 50 mm timing minimum. Treat the [responsive follow-up](../cl1857_travel_rebound/README.md) as development.

## Train from close misses

Train the [CL1855 velocity readout](../cl1855_travel_rate/README.md) again without changing its inputs. Select the lower of the first two eligible rises in millimeters. A slow paddle, missing contact or expired movement makes the value zero. Credit the fraction of the interval 18–62 mm that this weaker rise clears. This is the probability of earning a pair if the required height were drawn uniformly from that interval. The control receives the same weight on reaching 45 mm twice. Both retain discrete 45 mm rewards, costs for lost openings, motion quality and timing, and the same parameter search and samples of search noise. Grades do not change. No backpropagation.

On 79 active weak practice films, ordinary had 73 openings and five pairs. Survival had 73 and six, point had 76 and three. Both reached 79 powers against 78. The sum of minima over three timings was 68 ordinary, 67 survival and 73 point. The training objective favors survival on several near misses and tolerates some timing regressions. [Coefficients and learning curves](fit.json.gz).

## Previously studied simulated offers

On the same 72 fixed films and ordinary optical memory as CL1855, 23 selections changed 22 issued tapes. The [comparison](../../scripts/continual/pair_survival_score.py) preserves identical observations between choices and checks the ordinary grade at every timing. Each row reports nominal powers at 45 mm, paired awards, 50 mm powers, sums of per-drop minima over 13 time offsets, and rapid pitch turns. Timing at 50 mm can be recovered from each row's strict matrix. There were 11 third awards under all three main choices and zero fourth.

| Readout | Powers | Pairs | High | Minima 45 / 50 | Rapid measured / issued |
|---|---|---|---|---|---|
| Ordinary | 111 | 33 | 107 | 103 / 100 | 44 / 39 |
| CL1855 memory | 109 | 30 | 108 | 102 / 101 | 29 / 23 |
| Survival memory | 112 | 33 | 107 | 104 / 98 | 30 / 24 |
| Point memory | 111 | 32 | 109 | 104 / 102 | 27 / 25 |
| Survival without travel | 108 | 32 | 104 | 99 / 96 | 48 / 30 |
| Survival on every drop | 96 | 27 | 89 | 89 / 81 | 36 / 30 |
| Reversed survival | 104 | 26 | 100 | 96 / 93 | 55 / 47 |
| Hindsight survival | 115 | 36 | 109 | 107 / 101 | 41 / 34 |

On 181347 only, survival kept the ordinary second lift while point lost it. Neither removed an opening. On the 36 weak-material releases survival tied ordinary at 39 powers. The net gain on livelier material came from a mismatch in remembered context. Five-axis measured jerk divided by speed was 479.72 ordinary, 472.93 survival and 474.69 point. These films cannot establish which feedback law works better under new visual observations. CPU 105.51 s.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/pair_survival.py) · [Tests](../../tests/test_pair_survival.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.pair_survival
.venv/bin/python -m scripts.continual.pair_survival_score
.venv/bin/python -m pytest -q tests/test_pair_survival.py
```
