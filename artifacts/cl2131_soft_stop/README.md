# CL2131 · The arm settles sooner and loses its rally

**The learned movement slowed the blade well before the last visible frame. It gave up too many returns.** On 64 ordinary drops the 16 / 8 command profile reduced median simulated vertical travel after stopping from 69.6 to 10.5 mm, but only two offers retained three consecutive powered lifts, from 15. The intermediate profile kept the earlier opening count at both heights. It lost five out of five ordinary triples and 15 of 19 higher ones.

A request can stop changing immediately while a moving arm continues to respond. Keep all external stop and timing behavior unchanged. Learn how to change the current movement using the old proposal, issued and measured movement, reference error and age of the optical estimate. The [24 additional coefficients](../../scripts/continual/soft_stop131.py) are learned before testing, using evolution with a cost for residual travel on a separate held simulator. CL2130 face memory keeps updating during and across attempts. Control arms freeze it or reset it between drops. The earlier player retains its own updates. The age ablation turns off just the part of the new layer that depends on exposure time. The rest can still change a command on a fresh view.

## Development desks

Each comparison uses 64 offers including waits, with independent new trajectories from public projected camera feedback and the same optical onset. Eight interpretations of eight releases. Numbers are openings / pairs / triples / fourths, powered from contact two with ≥45 mm of simultaneous clearance and rise and upward speed above 50 mm/s. Travel is the **vertical path** of the simulated blade in 500 ms under hold, median of active offers. For the surprise column, interrupt after every active read, choose the largest path within each attempt, then take the median of the maxima. Values are in mm.

| Command | Drop | Earlier | New | New cleared | Age suppressed | Typical path, earlier → new | Surprise, earlier → new |
|---|---|---|---|---|---|---:|---:|
| 16 / 8 | Ordinary | 50 / 24 / 15 / 6 | 46 / 9 / 2 / 0 | 46 / 11 / 2 / 0 | 45 / 11 / 1 / 0 | 69.6 → 10.5 | 77.1 → 34.0 |
| 16 / 8 | Higher | 44 / 36 / 20 / 10 | 46 / 31 / 7 / 1 | 46 / 32 / 6 / 0 | 45 / 32 / 7 / 3 | 73.1 → 12.7 | 79.4 → 42.5 |
| 12 / 6 | Ordinary | 44 / 15 / 5 / 0 | 44 / 9 / 0 / 0 | 45 / 9 / 0 / 0 | 43 / 9 / 0 / 0 | 29.3 → 9.2 | 42.8 → 37.6 |
| 12 / 6 | Higher | 47 / 35 / 19 / 6 | 47 / 29 / 4 / 0 | 47 / 29 / 7 / 0 | 47 / 29 / 5 / 0 | 42.0 → 11.7 | 49.0 → 44.8 |

All 13,662 simulated holds begin right after a possible handoff to the supervisor. The 34-count target range does **not** bound actual travel. Over all possible stops the 16 / 8 peak absolute measured position dropped from 79.8 to 49.5 counts at ordinary height. At 12 / 6 it rose from 41.2 to 47.1. In the latter case 62 of 63 active attempts had some stop outside 34. Neither profile meets the performance requirement. No hardware change or safety claim.

On ordinary offers the new 16 / 8 movement lowered measured jerk per speed from 551 to 489 s⁻² and rapid reversals from 9.2 to 4.3/s. At 12 / 6 the corresponding changes were 627 to 461 and 7.9 to 4.2. Suppressing the age terms roughly doubled ordinary travel but brought back none of the lost triples. Test whether locking the normal fresh-image response prevents the change in movement from impairing contact.

## Broad practice and replication

Both 128-generation pilots passed their continuation tests. Among 1,152 comparisons, 16 / 8 retained 100 vs 119 triples and cut mean residual travel from 98.5 to 37.6 mm. At 12 / 6 it retained 99 vs 112 and cut travel from 67.4 to 40.1 mm. In the separate **2,304-offer** [16 / 8 test](high-screen.json) after 560 generations, 91 vs 174 triples, 57 gained and 140 displaced. In the [12 / 6 test](middle-screen.json), 95 vs 153, 36 gained and 94 displaced. Clearing history earned 99 in each. No claim of a robust online gain. The fixed late readout underperformed the encouraging early pilot. This is grounds for tracking competing costs explicitly.

[Earlier motor and simulation conditions](../cl2130_power_practice/README.md). Same synthetic approach extended to include wider tilt and a larger fraction of coupled actuators. 3,745 active proposals independently checked before training, 622 at fitted weights and 76,800 responsive decisions reissued. 488.57 production CPU seconds. [16 / 8 holds](high-stops.json.gz) · [12 / 6 holds](middle-stops.json.gz).

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/soft_stop131.py) · [Tests](../../tests/test_soft_stop131.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.soft_stop131_check
taskset -c 0 .venv/bin/python -m scripts.continual.soft_stop131_train high middle
taskset -c 0 .venv/bin/python -m scripts.continual.soft_stop131_screen high middle
taskset -c 0 .venv/bin/python -m scripts.continual.soft_stop131_panel high middle
taskset -c 0 .venv/bin/python -m scripts.continual.soft_stop131_score high middle join
.venv/bin/python -m pytest -q tests/test_soft_stop131.py
```
