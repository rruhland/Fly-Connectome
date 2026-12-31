# CL1953 · Interactive bounce court

A simulation loop can now issue a new five-axis reference, observe its consequences and revise it on the next read, including during motion after a retained target. On one CPU the median throughput at 96 simultaneous release lanes was **187,000 lane steps/s** over eight repeats of 59 exchanges. That is about 3,170 two-second drops per second for physics alone. Excludes tracker, learner, compiler, serialization and other application costs. No hardware or policy result.

**Equivalence.** [Recorded comparisons](results.json.gz) · [Scorer](../../scripts/continual/field_court_score.py) · [Native update](../../scripts/continual/field_court.cpp)

| Source | Comparison | Maximum error |
|---|---|---:|
| All 96 [CL1938](../cl1938_steady_sessions/README.md) reference sequences | 5,664 reads × five axes | 1.29 × 10⁻¹⁴° |
| [CL1294](../cl1294_sliding_impact/README.md) captured contacts under those references | 446 velocities, rises, radii, times and heights | 0 |
| CL1549 simultaneous speed dependence and disk recoil | 579 contacts, seven fields | 0 |
| [CL1939](../cl1939_directional_response/README.md) delayed positive opening vs independent step superposition | 5,664 three-axis reads | 1.39 × 10⁻¹³ counts |

An early rise calculation overcounted by up to .223 mm in four lanes. Use height just before the separation correction at the following impact, matching the reference definition. The stationary face has a small residual tilt in the original geometry, so the initialization test checks the first and following normals agree. All 14 tests pass.

**Boundary.** Each lane has its own command history, angular response, two damped flex modes, disk and spinning ball. The engine reuses the original forward kinematics, impact geometry, split step timing and tangential impulse. A 30 Hz read contains 20 gravity updates and two timing splits. The ball is scored until a miss, close repeat or fall. Encoder and blade motion continue afterward. The first state can be an archived prepared arm or an unexcited hold. No settings in these files describe a physical authorization or a demonstrated real actuator. Pressure, air drag, nonlinear servos, irregular bus timing and actual deformation remain uncertain. Use only simulated camera observations and public body measurements as policy inputs. No teacher or reward service belongs in an acting policy.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/field_court.py) · [Tests](../../tests/test_field_court.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.field_court_score
.venv/bin/python -m pytest -q tests/test_field_court.py
```
