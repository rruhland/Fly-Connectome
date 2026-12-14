# CL019 · Earlier flights helped predict fast arrivals

[Plan](PROTOCOL.md) · [Public estimator](../../scripts/continual/flight_memory.py) · [Sequential test](../../scripts/continual/flight_screen.py) · [Native replay](../../scripts/continual/flight_replay.py) · [Forecasts and scores](results.json) · [Referee tracks](referee.json)

At commitment, predict where and when the ball will cross y = −1.25 m. Learn a correction to a simple drag and bounce model by observing the future camera track, even on faults. The learner receives no native position or parameters. A 14-input recursive least squares fit keeps 238 doubles and an update counter. The test used the [CL008](../cl008_early_warning/README.md) ordered stream of 61 earlier replies followed by 36 earned arrivals on 22 other launches, scored before updating each time.

| Predictor | Camera | Native | Native ≥4 m/s |
|---|---:|---:|---:|
| Straight segments with bounce | 44.73 | 41.71 | 29.26 |
| Fixed drag and bounce | 35.93 | 30.92 | 31.30 |
| Mean correction | 24.74 | 20.55 | 16.92 |
| Carry and update | **16.97** | **13.36** | **10.22** |
| Earlier fit frozen | 17.54 | 13.63 | 10.75 |
| Cold and updating | 20.72 | 16.92 | 15.21 |
| Reset each point | 37.82 | 32.84 | 35.17 |
| Learn only on wins | 16.40 | 12.91 | 8.66 |
| Learn only on faults | 18.78 | 15.08 | 12.32 |
| Mismatched earlier errors | 27.07 | 23.42 | 20.34 |

Numbers are mean Euclidean error in mm with time valued at 4 m/s. Fast means incoming longitudinal speed at commitment, 17 shots. Native lateral, vertical and timing mean absolute errors fell from 2.98 mm, 19.99 mm and 4.84 ms with fixed drag to 2.87 mm, 8.92 mm and 1.76 ms. The two later panels scored 12.86 and 13.85 vs cold 19.93 and 13.90. Across the first six, carry scored 10.92 vs cold 28.79. For the last six it scored 13.38 vs 16.57. These blocks vary in difficulty. The native referee replayed all 36 without an intervening racket impact, checked encoder equality through the plane and interpolated between 60 Hz boundaries. Six public tracks were still descending when they crossed. Public targets contain tracker estimation error.

**Advance to a stroke test.** The predictive effect met the decision rule against the two physical approximations, mean bias, wrong pairing and cold start. Prior experience helped. Credit for learning beyond the prior failed. Wins alone did better pooled, and removing the strongest launch reversed the small native advantage over freezing. Nothing here establishes better play or the need for fault feedback. This tests a new predictor alongside the recorded motor, which already uses its own learned corrections.

The held forecasts took about 1.1 CPU seconds including input checks and all controls. The independent reissue took 102.68 CPU seconds. Run from the repository root with PYTHONPATH=.:src and single-threaded BLAS.

```sh
# Optional independent referee regeneration with MUJOCO_GL=egl
# .venv/bin/python -m scripts.continual.flight_replay
.venv/bin/python -m scripts.continual.flight_screen
.venv/bin/python -m pytest -q tests/test_flight_memory.py
```
