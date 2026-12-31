# Can memory inside a stroke improve the next bounce?

Adding four recurrent states failed to beat a simpler readout. **The best motor here uses the current visual estimate, reference, command rate and measured joint motion.** Across releases the existing CL1992 learner still estimates response from earlier evidence. The two kinds of memory can be separated.

| Motor | Public update between offers | Powers | At least 1 / 2 / 3 / 4 | At 50 mm, 1 / 2 / 3 | Measured turns/s |
|---|---|---:|---|---|---:|
| CL1992 | yes | 113 | 60 / 30 / 15 / 7 | 59 / 30 / 13 | 8.33 |
| Recurrent | yes | 110 | 57 / 32 / 13 / 6 | 55 / 32 / 12 | 8.40 |
| Same weights with state erased | yes | 115 | 58 / 31 / 17 / 8 | 57 / 31 / 15 | 8.77 |
| Independently trained feedforward | yes | **120** | 60 / 33 / 19 / 8 | 57 / 31 / 18 | 8.37 |
| Recurrent | frozen | 98 | 52 / 29 / 11 / 5 | 47 / 29 / 10 | 9.31 |

In this [second measurement](PAIRED.md) each role saw 16 simulated installations with four offers each. All five activated on 62 of 64. At 45 mm feedforward gained three pairs without losing a pair. It gained six triples and lost two. It raised measured jerk per unit speed from 527 to 550 and reduced travel during the subsequent hold from 8.16 to 7.00 counts on average. It also lost **two net openings at 50 mm**. No role reached eight. The recurrent comparison keeps the first commands identical and the learner changed stored evidence on 61 of 64 offers. The 12 extra powers from carrying across offers pertain to recurrence alone. A matched frozen feedforward comparison remains necessary.

Training used two coupled pairs of filters to change three continuous pitch rates in a fixed receipt loop. Population search without gradients used identical sampled offers and exposure in both models. The acquired readout has no clock, ball-contact flag, timer, episode number or teacher at runtime. Its feedforward comparison keeps exactly the same inputs, including previous rates. A learned static map of an observed state can still produce dynamic motions.

[Correction to practice](SEPARATION.md) records a radius error in the initial proxy. The vertical version and its results remain available in [vertical](vertical). Corrected practice used the blade normal and full contact separation. On 768 simplified offers, CL1992 reached 346 pairs (321 at 50 mm), recurrent reached 351 (329), erased reached 350 (324), and independently trained feedforward reached 355 (330). The proxy and paired tests use the usual powered rise based on ball height. The latter does **not** independently enforce clearance from a moving face. No physical outcome, Desk response validation or default change. Continue with the feedforward comparison on new installations and actuator models.

For reproduction, retain [both plans](PAIRED.md), the correction note and both earlier source files in vertical. To regenerate the initial diagnostic separately, use the two archived modules in place of their corresponding current fit and probe modules in a disposable checkout and run only the first three commands below. Place the resulting three npz files in vertical. Restore the current source before running the full corrected sequence. The saved array values and histories can be checked independently of elapsed times.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/pitch_echo.py) · [Tests](../../tests/test_pitch_echo.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.pitch_echo_fit memory
taskset -c 0 .venv/bin/python -m scripts.continual.pitch_echo_fit static
taskset -c 0 .venv/bin/python -m scripts.continual.pitch_echo_probe
taskset -c 0 .venv/bin/python -m scripts.continual.pitch_echo_panel
taskset -c 0 .venv/bin/python -m scripts.continual.pitch_echo_score
.venv/bin/python -m pytest -q tests/test_pitch_echo.py
```
