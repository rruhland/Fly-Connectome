# CL1884 · Calibration under shorter flights

**Nine powered lifts on 24 drops with or without ongoing updates.** Both medians zero. The shorter interval reached the intended stress range. Only one drop produced a pair. No drop entered the cyclic response. Calibration can change the arm before the first eligible strike yet the task still fails.

Start with six new A,A,B,A histories. Change both setup and restitution band at B, vary release height and spin, and keep the additional delay and ringing from [CL1882](../cl1882_depth_rescue/README.md). Compare the ordinary combined player with its arm updates frozen after the same automatic Ready. Disable the previous extra reach for both. The ordinary movement includes earlier table and bouncing practice. Each drop is a fresh start with no memory of earlier drops in the history. Four holds on each branch stayed inactive. The [replay](../../scripts/continual/short_flight_score.py) checks matched origins, commands, encoder responses, contacts and timing. Stored states and mechanics are for grading.

| Measurement | Online | Frozen |
|---|---:|---:|
| Opened / reached two / three | 8 / 1 / 0 | 8 / 1 / 0 |
| Powers at 45 / 50 mm | 9 / 5 | 9 / 5 |
| Summed minima at 45 / 50 mm over thirteen shifts | 5 / 5 | 5 / 5 |
| Active within uninterrupted high flight | 9 | 9 |
| A / A / B / A powers | 4 / 2 / 1 / 2 | 4 / 2 / 1 / 2 |
| Rapid measured / issued turns | 6 / 6 | 5 / 9 |
| Measured speed °/s | 19.86 | 19.69 |
| Measured jerk per speed | 439.56 | 443.69 |
| Mean travel over 500 ms after expiry, degrees | .219 | .202 |

All individual scores agreed despite 19 changed command histories. Of 22 activated starts, 18 had a changed write before the second physical contact and 15 had a half-count measured pitch difference. None developed a 1 mm projected depth difference by then. Conditional median first issued change 67 ms and measured change 183 ms. No new smoothness or learning claim. [CL1885](../cl1885_short_lift/README.md) explores whether changing the timing or effort could have mattered.

## Coverage of the recorded setup

Using [CL1883](../cl1883_desk_deadline/README.md) host clocks with an assumed 40 ms age on both sides, first and second visible lows came at medians 48 and 274 ms here vs 71 and 263 on Desk. Between lows, 224 vs 192 ms. Seventeen of 19 short pairs were under eight reads vs five of seven on Desk. The first confirmation left 140 vs 96 ms. Three short pairs missed the physical times by over 50 ms with that assumption. [CL1886](../cl1886_face_travel/README.md) used the exact simulated exposures and found all 19 within tolerance, **110 ms** median lead vs 103 ms to actual collision. Three activated attempts lacked a retained pair, two never activated. Twelve of 24 had a third visible low vs two of eight on Desk. Horizontal drift was rightward on only six of 19 vs seven of seven. Timing overlap is insufficient to infer equivalent real-world performance. Generation 292.85 CPU seconds and verification 91.00.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/short_flight.py) · [Tests](../../tests/test_short_flight.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.short_flight 0
.venv/bin/python -m scripts.continual.short_flight 1
.venv/bin/python -m scripts.continual.short_flight 2
.venv/bin/python -m scripts.continual.short_flight_score
.venv/bin/python -m pytest -q tests/test_short_flight.py
```
