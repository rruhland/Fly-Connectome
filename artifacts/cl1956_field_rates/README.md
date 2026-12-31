# CL1956 · Direct rates without preparation

On 192 quick-arm drops with a lively ball **140 reached three powered returns and 68 reached four** after the opening contact. On 192 drops using arm responses fitted to Desk and a less elastic ball, separate training raised openings from 30 to 121 but only **seven** reached two. The motion still spends nearly all available travel. No powered first impacts with any trained policy. No eight-return runs.

[Comparison lock](COMPARE.md) · [Search](../../scripts/continual/field_rates_train.py) · [Drops](../../scripts/continual/field_drops.py) · [Scoring](../../scripts/continual/field_rates_score.py)

**What is learned.** A population search fits 36 coefficients in a continuous feedback controller. At 30 Hz each of three pitches reads the last issued reference and rate, measured angles and changes, and the delayed vertical gap and speed in the simulated side camera. It predicts its next rate directly, subject to the same simulated rate, change and travel budget. There is no timed stroke, motion preparation, supplied impact phase, arm label, backpropagation or control-time search. Pan and roll stay at Ready. Each movement changes both the next exposures and the actual collision in [CL1953](../cl1953_field_court/README.md). All tests use the final search mean. Weights remain fixed throughout each evaluation. There is no table donor, carry across drops or deployment learning in this experiment.

**What the conditions mean.** Every group uses a stationary face and ball before release. Heights .194–.249 m, lateral offsets, drift, spin, tilt, two flex modes and residual oscillation vary. Quick uses a faster interpolation of historical response curves, slightly narrower displacement and restitution .74–.80. Lively and soft use historical simulated responses with .68–.78 and .51–.59. Desk uses scaled variants of [CL1939](../cl1939_directional_response/README.md), including assumptions for the unsupported direction, with .52–.65. Broad interpolates the simulated and fitted responses, .52–.78. None are independent hardware. The simplified camera uses a delayed pinhole observation at 33–87 ms, pixel quantization and noise, scale variation and missing frames. These are idealized projected centers. Neither a vision detector nor a release safeguard is validated.

## Results on new development drops

Each cell reports **total consecutive powered returns / drops reaching two**, 192 offers per row. Every drop activated this simplified gate. Count from physical contact two, local upward speed above 50 mm/s and measured peak at least 45 mm above separation before optical expiry or the 60th exchange. First impact alone never counts. Stationary has zero throughout. The ablations use the quick motor for quick and lively, the Desk motor for soft and Desk, and the broad motor for broad. Replace measured angles with references or suppress all gap and velocity evidence to the motor after activation while leaving the expiry check intact.

| Conditions | Quick | Desk | Quick then broad | Replace encoders | Remove ball |
|---|---:|---:|---:|---:|---:|
| Quick | 601 / 177 | 139 / 35 | 337 / 113 | 474 / 171 | 11 / 0 |
| Lively | 405 / 138 | 205 / 46 | 407 / 131 | 306 / 106 | 57 / 3 |
| Soft | 29 / 0 | 21 / 0 | 86 / 3 | 26 / 0 | 0 / 0 |
| Desk | 30 / 0 | 128 / 7 | 115 / 2 | 126 / 2 | 1 / 0 |
| Broad | 200 / 50 | 190 / 45 | 280 / 81 | 148 / 24 | 19 / 3 |

Quick on quick, median three and peak six. Desk on Desk, median one and peak two. Broad on broad, median one and peak five. Using 50 mm instead, the corresponding opening / two / three counts are 187 / 174 / 134, 96 / 4 / 0 and 152 / 70 / 27. The mixed motor gives up 64 of 187 opening successes in aggregate on quick arms. Removing body feedback costs just two returns on Desk but 132 on broad. First-impact upward motion with ball evidence removed can help early height on some faster releases. It rarely survives the next exchange.

**Cost.** Mean measured rapid reversals/s across all five axes 14.84, 2.89 and 7.52 in the same three comparisons. This counts opposite velocities above .03 rad/s within three reads of a nonzero move, including turns in a regular oscillation. Mean per-drop measured RMS jerk / speed 547, 487, 550 s⁻². Mean peak pitch reference 31.67, 34.00 and 33.82 counts against a 34-count bound. Mean Euclidean joint path in the first 15 retained reads after expiry 11.16, .13 and 7.30 counts. Further training needs a smoothness comparison with similar useful work, plus actual camera evidence and observed controls. The speed-up also makes these results sensitive to response and sensor mismatch.

**Budget and limitations.** Training used 37,120 quick rollouts, 95,040 separate Desk rollouts and 190,080 additional broad rollouts. CPU 11.03, 24.98, 56.91 s, plus 6.33 scoring. Unequal budgets and different groups preclude a general training-efficiency claim. The surrogate credits near misses in height and timing, while evaluation requires complete observed peaks. Earlier 128-drop pilot on quick gave 125 openings, including 91 triples. On Desk quick gave 23 openings, independent practice 88 and seven pairs. Those pilots were inspected. The new development comparison is distinct from both pilots and from the reserved hardware-like suite. No command to a real robot.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/field_rates.py) · [Tests](../../tests/test_field_rates.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.field_rates_train quick 195601 --iters 80 --n 16 --size 28
.venv/bin/python -m scripts.continual.field_rates_train desk 195602 --iters 120 --n 24 --size 32
.venv/bin/python -m scripts.continual.field_rates_train broad 195603 --iters 180 --n 32 --steps 40 --size 32 --init artifacts/cl1956_field_rates/quick-195601.npz
.venv/bin/python -m scripts.continual.field_rates_score
.venv/bin/python -m pytest -q tests/test_field_rates.py
```
