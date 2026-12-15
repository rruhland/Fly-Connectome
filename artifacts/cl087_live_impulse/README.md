# CL087 · Learning an attachment correction during table tennis

[Protocol](PROTOCOL.md) · [Recount and decisions](results.json)

Sixteen new openings on the stand against TT2260. Each offset had its own cold memory and four complete starts. All roles used the same TT2051 joint motor. Only the first usable sign of the twist measured from a public outgoing track and encoders could change the motor. It shifted the wrist target by the opposite .12 rad. No twist label or award entered the decision. The compact wrist view was passive.

| Update | +.10 | −.10 | +.14 | −.14 | Total | Median | Zeros | Opponent replies |
|---|---|---|---|---|---|---|---|---|
| Disabled | 2 | 2 | 3 | 3 | 10 | .5 | 8 | 10/10 |
| Clear each start | 4 | 4 | 5 | 3 | 16 | .5 | 8 | 15/16 |
| Carry | 8 | 6 | 4 | 5 | 23 | 1 | 4 | 23/23 |

Both comparisons passed the pilot criteria. Relative to disabled, carry changed 15 games and saved six first changed strokes with zero displaced wins. Relative to reset, it changed 11 openings and saved four with zero displaced wins. Later trajectories diverge. On +.14 it shortened one streak from four to two while saving another opening. The single opponent miss in reset led to another serve within the same streak. Every streak ended on an arm failure.

Carry obtained 26 readings on 39 attempts, including 23 before a subsequent stroke with 58–98 ticks to spare. On +.10 the first start produced no usable estimate. All four memories came from legal returns. This experiment alone says little about learning from mistakes. On earned shots the player converted 11/23 including 5/9 high and 5/8 deep. The partner issued 15 regular, five depth and three arc replies with no recorded specialized fallback. Across the three dependent arms it missed once on 49 legal returns. Neither reach nor a 99% population rate is established. Longest streak five. This remains far from rapid qualification.

The score script verifies the TT462 counts, file digests, all 3,055 active-window commands, time order and decisions from each role's own camera packets. Each role started from identical public history through the first changed stroke. Native workers recorded 215.82 CPU seconds. Run from the repository root. Keep the original allocation. The native runner refuses to overwrite a recorded arm.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
# For a clean output folder only, repeat for each slot 0..3 and carry, zero, reset
# .venv/bin/python -m scripts.continual.live_impulse 0 carry
.venv/bin/python -m scripts.continual.live_impulse_score
.venv/bin/python -m pytest -q tests/test_live_impulse.py
```
