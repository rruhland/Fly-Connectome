# CL1914 · One earlier movement can elicit triples at a cost

Of 32 joint-specific readouts and rehearsal, training chose rehearsal for the common policy and for the constant ball. The speed-dependent specialist came from practice example 190204. It reached four triples on 16 later releases, lost four pairs, and raised rapid measured turns from three to 41. The [CL1911 shared fit](../cl1911_third_cycle/README.md) gives a better candidate for testing with responsive cameras.

[Practice rewards and weights](bank.json.gz) · [Fit](../../scripts/continual/velocity_memory_fit.py) · [Scoring](../../scripts/continual/velocity_memory_score.py). Learn a general 25-feature temporal readout independently per joint by regression on each practice teacher. These are earlier CL1911 diagnostic solutions using hindsight, one per training condition. The fitted policy receives the initial optical forecast and switches from rehearsal after the first visible low. The new readout has independent joint weights and no late body term. Limiters, position and camera checks remain. Pick using only the first four CL1902 drops per setup and material, including timing retention and movement costs in the score. Score every other offer on the archived camera sequences with fresh pitch commands and arm simulation. Reference here is rehearsal. No live use or claim of success in responsive play.

| Data and choice | Powered | 45 mm floor | 50 mm floor | Triples | Openings lost | Measured / issued rapid turns |
|---|---:|---:|---:|---:|---:|---:|
| Practice 32, common | 50 | 46 | 44 | 0 | 0 | 7 / 15 |
| Practice, speed specialist always | 59 | 52 | 42 | 10 | 2 | 85 / 91 |
| Practice, material disclosed | 63 | 58 | 51 | 10 | 0 | 46 / 53 |
| Later 16, common | 28 | 27 | 23 | 0 | 0 | 3 / 2 |
| Later, speed specialist always | 29 | 26 | 24 | 4 | 0 | 41 / 38 |
| Later, material disclosed | 33 | 29 | 25 | 4 | 0 | 22 / 20 |

The disclosed-material rows use privileged information only for analysis. On later releases the specialist increased measured jerk per speed from 431 to 527 s⁻² at 18.92 vs 19.15°/s. Even allowing hindsight at each release and demanding no losses at both heights and all 13 offsets, same vs separate choice for the two materials reached 30 vs 33. Enforcing no additional measured and issued rapid turns left 28 vs 28. Same result on practice at 50 vs 50. Although the specialist can make a third lift, it offers no extra measured power under these motion constraints. No additional selector fitted.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/velocity_memory.py) · [Tests](../../tests/test_velocity_memory.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.velocity_memory_fit
.venv/bin/python -m scripts.continual.velocity_memory_score
.venv/bin/python -m pytest -q tests/test_velocity_memory.py
```
