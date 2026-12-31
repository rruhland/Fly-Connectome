# CL2044 · Better prediction of an unfamiliar ball did not improve control

**Keep the existing motor memory.** [CL2040](../cl2040_surface_memory/README.md) learned from measured high-speed impacts. At Desk speeds the same idea made the next supported apparent rebound ratio easier to predict through the cameras. Its CL2039 motor could not turn that into more simultaneous 45 mm pairs or triples. Keeping old contexts in the filter changed no aggregate 45 mm count vs forgetting on either assumed arm.

Each of 24 synthetic installations received 12 releases. Change the contact law for the middle four, restore it for the last four. Change the camera mount on the first two with the new law. The learner sees delayed projected marks from both cameras and acknowledged motion, without any change notice. The first observed visual turn after each completed drop updates a distribution over the additional apparent response, preserving the [CL1981](../cl1981_speed_curve/README.md) lower-speed slope, body and trust. No physical coefficients transfer from the high-speed data. All five players use the same acquired [CL2039](../cl2039_response_rate/README.md) direct motor. Every history and issued motion was rechecked with the previous public inputs. The independent dense replay and 500 ms hold are scored from the actual issued trajectory.

| Updates on 288 offers | Signed opening / pair / triple / four | Desk opening / pair / triple / four |
|---|---:|---:|
| Existing | 164 / 66 / 22 / 5 | 168 / 66 / 15 / 4 |
| With historical contexts | 166 / 66 / 18 / 6 | 166 / 65 / 14 / 5 |
| Without historical contexts | 166 / 66 / 18 / 6 | 166 / 65 / 14 / 5 |
| Half-step estimate | 166 / 68 / 17 / 6 | 170 / 65 / 16 / 4 |
| Frozen | 164 / 64 / 19 / 10 | 158 / 57 / 18 / 6 |

The cases under the two arm responses share drops. No eights. Count consecutive powered hits from contact two, requiring 45 mm of simultaneous rise and clearance above the moving face. At 50 mm, new vs existing pairs were 55 vs 56 and 61 vs 62. On signed the new rule gained and lost a pair. On Desk it gained three and lost four. The first changed reference preceded the second impact on 183 and 189 offers. A rounded change in measured pitch did so on 167 and 169. The median interval between these changes was two and three reads.

All memory rules also forecast from a shared history recorded by the existing motor. Mean absolute error on available first visual turns fell .0562→.0448 and .0562→.0442. That measures a camera observation, not true restitution. This gain met the criterion for the Desk replication. The paired action tests failed. Excluding the first surprise and separating restoration are available under `phases` in the results.

[Responsive test](../../scripts/continual/surface_return44_play.py) · [Initial decision](decision.json) · [Scoring](../../scripts/continual/surface_return44_score.py)

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/surface_return44.py) · [Tests](../../tests/test_surface_return44.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.surface_return44_play test
taskset -c 0 .venv/bin/python -m scripts.continual.surface_return44_score
taskset -c 0 .venv/bin/python -m scripts.continual.surface_return44_play desk
taskset -c 0 .venv/bin/python -m scripts.continual.surface_return44_score finish
.venv/bin/python -m pytest -q tests/test_surface_return44.py
```
