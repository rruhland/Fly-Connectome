# CL2141 · Learning when to reuse an earlier drop

The learner changed joint commands on 447 and 626 of 2,304 stable drops using earlier experience. It recovered three powered lifts on three new drops at the earlier speed and displaced two previous successes at that level. Almost all the gain seen after changes in the wider test came when revisiting a handful of setups. **Keep this as an experiment.** Neither speed earned a rolling-camera trial.

## What is learned

One model estimates the value of seven existing joint feedback functions from the rising cue alone. A second predicts how useful each will be after seeing a particular earlier history and how likely the two observations are to come from the same setup. Each received 13,673 single or 22,730 paired training observations, respectively. Practice includes recombined histories and failed attempts. Only the actual measured response of the chosen movement is saved in play. The current cue and each remembered example enter the same mapping, with greater influence for recent compatible examples. The posture is the same for all options. Optical adaptation during the movement resets on every offer in every role. No hidden variables, contacts, lookahead or quality score enter the actor.

## New stable installations

384 simulated installations with six attempts each per profile. The camera approximation, holds and 34-count limits follow [CL2139](../cl2139_shared_practice/README.md). Counts include misses and waits. The first attempt was identical with and without memory, with 194 / 60 / 11 and 200 / 68 / 25 at one, two and three powered lifts.

| Simulated increments | Memory | ≥1 | ≥2 | ≥3 | ≥4 | ≥8 | Lifts |
|---|---|---:|---:|---:|---:|---:|---:|
| 8 / 4 | Clear | 1133 | 330 | 75 | 13 | 0 | 1553 |
| | Retrieve | 1133 | 328 | 76 | 14 | 0 | 1553 |
| | Uniform | 1132 | 327 | 75 | 14 | 0 | 1550 |
| | Wrong | 1134 | 326 | 75 | 15 | 0 | 1552 |
| 12 / 6 | Clear | 1208 | 401 | 128 | 57 | 1 | 1857 |
| | Retrieve | 1205 | 403 | 132 | 64 | 2 | 1866 |
| | Uniform | 1204 | 403 | 131 | 63 | 3 | 1865 |
| | Wrong | 1210 | 400 | 124 | 55 | 2 | 1855 |

The comparison with clearing required a 5% increase in pairs plus triples, higher total and at least 98% of openings. Paired differences in triples were +1 and +4, with descriptive clustered 95% resampling intervals of −3 to +5 and −6 to +15. The 12 / 6 intervention gained 12 and displaced eight. Normalized jerk increased slightly at both rates. Full comparisons include [8 / 4](screen-regular.json) and [12 / 6](screen-middle.json) trajectories summarized by threshold, offer index, replacements of body or flight memories, motor and motion changes.

## Unexpected changes

Each of 128 other installations contributed four initial attempts. Five separate continuations then changed material, tilt, actuator response, drop and optical delivery, or all four. Four attempts in the changed environment were followed by four different drops in the original setup. No actor knew of a change except the explicit comparison that cleared on every boundary. A sixth unchanged branch was kept separate. These are 5,120 exposure rows per role across five branches. Treat all observations from one installation as a single unit.

| Triples | Retrieve | Clear | Uniform | First | Latest | Clear on boundaries |
|---|---:|---:|---:|---:|---:|---:|
| 8 / 4 | 254 | 227 | 253 | 248 | 241 | 237 |
| 12 / 6 | 315 | 320 | 310 | 312 | 325 | 329 |

At 8 / 4, 31 triples gained and four lost. +4 on changed settings and +23 on restoration. Just five independent installations contributed that +23, including one supplying all three extra first attempts on restoration. Removing the best installation from the pooled contrast leaves +21. Using a uniform vote loses only one triple. At 12 / 6 there were 80 extra total lifts, including 26 reaching eight versus 17 for cleared memory. But 16 triples gained and 21 lost. [Earlier rate](switch-regular.json) and [larger rate](switch-middle.json) show each change. These are development effects in simulation. Neither identifies a property of the physical arm or validates a new reference rate.

The choice between seven movements leaves a gap between strong hindsight and weak online selection. A different intervention could change the measured early trajectory itself and give the next lesson a clear prediction to test.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/memory_query141.py) · [Tests](../../tests/test_memory_query141.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.memory_query141_train regular middle
taskset -c 0 .venv/bin/python -m scripts.continual.memory_query141_screen regular middle
taskset -c 0 .venv/bin/python -m scripts.continual.memory_query141_switch regular middle
taskset -c 0 .venv/bin/python -m scripts.continual.memory_query141_score
.venv/bin/python -m pytest -q tests/test_memory_query141.py
```
