# CL1908 · Mixing old and new practice protected some openings

**On 36 varied offers the new-only fit lost seven opening lifts. Rehearsal recovered five.** The old player still won by two. On the 16 later paired offers the rehearsed readout gained eight powered lifts and made fewer abrupt turns. It moved 7.9% faster. No promotion.

[Recent fit](recent.json.gz) · [Rehearsed fit](rehearsal.json.gz) · [Scorer](../../scripts/continual/motor_rehearsal_score.py) · [Joint opportunity](joint.json.gz)

## Carry a motor skill, revisit weaker rebounds

Continue training the [CL1907](../cl1907_phase_motor/README.md) warm start. Charge directly for losing an opening, increased jerk per speed, abrupt turns, speed differences and residual pitch travel on each release. Reward gaining powers with preservation of movement quality. The objective uses one timing perturbation per training iteration. Regrade finalists across five. Identical random numbers and parameter search budgets per arm. Rehearsal adds 22 active offers from CL1884 to every iteration with the original 32. This costs more simulation. The two inactive CL1884 offers count at evaluation. These comparisons test rehearsal during offline practice. No earlier-offer memory in the deployed readout. Encoder updates continue in each offer.

| Panel | Powers, original / recent / rehearsal | Timing floor | Openings lost, recent / rehearsal | Measured rapid turns |
|---|---:|---:|---:|---:|
| 32 source offers | 40 / 57 / 50 | 38 / 53 / 46 | 0 / 0 | 26 / 11 / 7 |
| 24 weak practice offers | 9 / 7 / 10 | 5 / 5 / 6 | 3 / 1 | 7 / 6 / 2 |
| 16 later source offers | 20 / 29 / 28 | 20 / 28 / 27 | 0 / 0 | 14 / 3 / 3 |
| 36 varied | 13 / 6 / 11 | 9 / 4 / 5 | 7 / 2 | 8 / 5 / 4 |
| 24 raised 40 mm | 12 / 12 / 12 | 11 / 12 / 12 | 2 / 1 | 13 / 10 / 3 |
| 24 raised 80 mm | 9 / 10 / 10 | 8 / 9 / 8 | 1 / 0 | 9 / 5 / 1 |
| 24 re-aimed | 15 / 17 / 15 | 14 / 15 / 14 | 1 / 0 | 15 / 8 / 4 |

Same mechanics, optics and overlap caveats as CL1907. The 16 later offers include both laws across four known setups. The rehearsal gains were +4 / +1 / +1 / +2. Freezing the body observer after Ready gave 25 powers vs 28. Five-joint measured speed rose from 17.75 to 19.15°/s and measured jerk per speed fell from 463 to 431 s⁻². Absolute jerk was slightly higher at 8235 vs 8198°/s³. Issued rapid turns fell from 14 to 2. Mean 500 ms residual travel fell .24 → .05°. No triples. The 36 varied offers had 11 openings with rehearsal, ten with the frozen observer and 13 originally. Training data and prior results have already been examined. Require independent responsive experience.

## Can smooth gains coexist?

On 48 CL1902 histories compare the original, both CL1907 fits and both new fits. Protect every one of 26 timing and height grades, issued and measured rapid turns, measured speed within 5%, nonincreasing measured jerk per speed, and complete tail. The [paired audit](../../scripts/continual/motor_rehearsal_joint.py) allows a tie on one material and a gain on the other. With hindsight a shared choice per matched pair could reach **63 vs 60**. Separate choices per material reached 69. The stricter common field in the main results file requires the chosen alternative to improve both sides and gets 62. Use the paired audit for compatibility. The additional gains occupy three independent setups. A tie on a particular outcome can still entail different movement. Test new bodies and responsive cameras before proposing any selector.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/motor_rehearsal.py) · [Tests](../../tests/test_motor_rehearsal.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.motor_rehearsal recent
.venv/bin/python -m scripts.continual.motor_rehearsal rehearsal
.venv/bin/python -m scripts.continual.motor_rehearsal_score
.venv/bin/python -m scripts.continual.motor_rehearsal_joint
.venv/bin/python -m pytest -q tests/test_motor_rehearsal.py
```
