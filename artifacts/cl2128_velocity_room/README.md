# CL2128 · Does this arm model have enough speed?

**Faster requests open up longer sequences in simulation. They also amplify motion after the stop.** This is a mechanism test using the exact simulated future. No physical limit was changed. No trajectory in this study is a movement proposal for the SO-101.

The [earlier search](../cl2115_grip_cycle/README.md) changed how much the moving grip influenced the blade. Here the grip and body are fixed at the reconstructed shared desk response. All profiles keep the same excursion, joints, 30 Hz reference clock, servo model, blade inertia and speed limits. The profile numbers are counts per read and maximum change of that increment. Each intervention changes both the allowed references and the search distribution. A failure to find an example leaves feasibility open.

| Drop | Profile | ≥1 | ≥2 | ≥3 | ≥4 | ≥8 | ≥8 at +5 ms | ≥4 by earlier expiry |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 8 / 4 | 32 | 2 | 0 | 0 | 0 | 0 | 0 |
| | 8 / 8 | 42 | 16 | 6 | 0 | 0 | 0 | 0 |
| | 12 / 6 | 41 | 17 | 11 | 3 | 0 | 0 | 2 |
| | 16 / 8 | 48 | 31 | 22 | 18 | 14 | 3 | 8 |
| +160 mm | 8 / 4 | 50 | 16 | 3 | 0 | 0 | 0 | 0 |
| | 8 / 8 | 50 | 32 | 14 | 10 | 0 | 0 | 8 |
| | 12 / 6 | 50 | 43 | 27 | 19 | 11 | 5 | 7 |
| | 16 / 8 | 50 | 46 | 39 | 35 | 32 | 24 | 5 |

All 64 offers per row, including waits. Eight plausible physical explanations of the same eight drops. Preserve the [public optical cue](../cl2111_reversal/README.md) of the recorded simulation at each height. The offline teacher then sees the future. Count consecutive powered lifts from contact two, each with local upward speed above 50 mm/s, simultaneous ball rise and separation of 45 mm. All 14 and 32 eights at 16 / 8 also met 50 mm. Five and 18 came from the four speed-independent models. An extra 5 ms changed receipt delay alone with the same tape. **No eights** fit within the original 60 reads, let alone the earlier recorded optical expiry. The longer teacher observes four seconds. No subsequent visual check has been assumed.

## Movement cost

On ordinary drops the 8 / 4, 12 / 6 and 16 / 8 profiles respectively reached instantaneous joint peaks of 30.8, 45.2 and 97.5 degrees/s. Average measured normalized jerk rose from 433 to 565 and 585 s⁻² and quick reversals from 0.05 to 0.71 and 3.21/s across the window including waits. Mean vertical travel of the blade center in the 500 ms hold was 18.2, 29.7 and 34.8 mm. The latter had a 99.6 mm maximum and up to 18.7 mm of overshoot outside the interval between initial and final heights. At +160 mm the peak speed reached the model ceiling of 100 degrees/s and maximum travel was 104.6 mm.

The public Desk 65 recordings 51–58 have eight first command offsets above 8.1 counts on at least one axis, four above 12.1, and **none of 197** subsequent reference differences above 8.1. This is weak support for predicting the effects of repeated fast turns. Test the mechanism with a public controller, renewed camera feedback and explicit stopping costs before drawing conclusions about transfer. These measurements cannot certify physical operation.

[Issued simulator references](tapes.npz) · [dense replay grades and movement](rows.json.gz). 55.00 CPU seconds for search and checks.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/velocity_room128.py) · [Tests](../../tests/test_velocity_room128.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.velocity_room128
taskset -c 0 .venv/bin/python -m scripts.continual.velocity_room128_score
.venv/bin/python -m pytest -q tests/test_velocity_room128.py
```
