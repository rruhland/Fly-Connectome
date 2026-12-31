# Learn the arrival error from the next few optical readings

**A much better estimate saved two previously unreachable wide returns. Keep the prediction work, hold back the motor.** A further save on the later roster came with a displaced prior win. One other swing intersected the table. The corrected movement was less smooth. There is no general online advantage.

## When will the ball get there?

Start at the public stroke cue. Use four further readings, including the change in apparent motion, a gravity/drag forecast and an equivariant left/right representation. A regularized recursive least-squares readout learns to predict a subsequent optical estimate of the flight at the reference plane. The target comes from an incoming packet between −1.155 and −1.307 m, without requiring contact or an outgoing ball. Learn once, always after prediction. CL909 supplied 159 successes and 24 misses. Reinitialize each CL2017 roster with the same trained prior. Subsequent updates came from 187 successes and 24 misses on earlier, 203 and 23 on next. These counts include openings and other strokes. All 98 evaluated wide shots had both a key and a later optical target.

Average time discrepancy in milliseconds against that later observation, [including all predictions](reading.json). This measures consistency between readings. Neither time is an independently measured impact.

| Forecast | All 98 | 25 with initial error above two reads |
|---|---:|---:|
| First forecast | 20.94 | 58.40 |
| CL2013 unit revision | 4.53 | 4.27 |
| Four-read raw projection | 11.57 | 11.40 |
| Trained frozen | 2.82 | 2.87 |
| Updating from cold | 3.28 | 3.60 |
| Trained and updating | 2.59 | 2.56 |

## Do the rates improve?

[Before the native test](MOTION.md), fix a continuous taper for small revisions. Leave the first four commands unchanged. Read the existing pressure motor at the revised forecast and blend in the cumulative difference smoothly. The two [CL2017](../cl2017_rival_guarded/README.md) archives are reused development data.

| Local movement | Legal | All three heights | Saved / lost |
|---|---:|---:|---:|
| CL2047 | 84 | 77 | 0 / 0 |
| Updating with prior | 86 | 82 | 3 / 1 |
| Frozen | 85 | 81 | 2 / 1 |
| Updating cold | 87 | 82 | 3 / 0 |
| Unit revision | 85 | 82 | 2 / 1 |
| Timing and forward speed only | 84 | 80 | 1 / 1 |
| Without taper | 87 | 85 | 5 / 2 |

The primary gains on earlier games 17 and 18 survived both ±1 mm height changes. Those two positions defeated the movement variations in [CL2033](../cl2033_rival_lesson/README.md) and [CL2051](../cl2051_rival_drive/README.md). Timing and forward speed alone saved neither. On next game 7, the primary lost a legal shot when the forward exit speed fell from 2.31 to 2.12 m/s. A different swing in that game recorded three negative 480 Hz samples down to −.70 mm with the new movement.

Across 22 changed prefixes per panel, mean jerk per speed rose 926→1,042 and 844→941 at roughly similar speed. Clearance checks were for primary and matched baseline where changed. Two losing movements on both sides terminated in the simulator before the archive window ended. The initial scoring check assumed full coverage. The saved score records these separately and rejects truncation of any nominal win. No change to movement or grades. The untapered and cold diagnostics need their own safety and displacement checks. Future work should learn how much speed the arm will retain while revising a swing. Neither local gains nor correcting an estimate prove improvement in a match. Saved CPU cost 99.29 seconds.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_transit53.py) · [Tests](../../tests/test_rival_transit53.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_transit53_read
taskset -c 0 .venv/bin/python -m scripts.continual.rival_transit53_play earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_transit53_play next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_transit53_score
.venv/bin/python -m pytest -q tests/test_rival_transit53.py
```
