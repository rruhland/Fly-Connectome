# Unchanged scores on twelve fresh rapid games

The [TT1506 joint target](../tt1506_servo_limits/README.md) recovered two earlier faults and extended those games by seven awards. On **12 new complete starts** against [TT1366](../tt1366_spin_games/README.md), both players scored 2, 2, 2, 2, 2, 1, 1, 5, 2, 3, 1, 2. Median 2, total 25, no immediate failures. The physical opponent answered 25/25 for each. The new target took over once, on the second shot of slot 10. Both players lost that shot. The preassigned test failed its improvement criteria. Keep the ordinary player.

Each player started with the same TT994 experience and independently carried updates through all twelve failures. The intervention used the identical TT1506 policy file. After an award in the same point, the camera and encoders select one direct motor setting from prior practice. No lookahead. The rapid wing rule applied to seven of the 25 subsequent approaches. Only one of those seven received a positive score for changing the movement. Eight of the twelve losses lay outside this class. The subsequent [coverage diagnostic](../tt1508_all_replies/README.md) asks which errors the available actions could have corrected.

## What reached the arm

[TT1185](../../scripts/experimental/tt1185_switch_audit.py) compares actual consecutive incoming shots within each point. Large changes use 24 cm lateral, 12 cm vertical, 0.90 m/s forward speed, 15° horizontal angle and 25 cm bounce depth. Rows overlap. Lateral position and angle are related. Three transitions lacked an observation at the comparison line. All three were losses.

| Received change | Legal arm returns / chances |
|---|---:|
| Opening | 12/12 |
| All subsequent | 13/25 |
| No threshold crossed | 2/2 |
| One threshold crossed | 1/1 |
| Two or more | 10/19 |
| Two or more on consecutive transitions, scoring the second | 4/9 |
| Opposite wings, both at least 12 cm from center | 6/11 |
| Lateral | 8/15 |
| Height | 5/10 |
| Pace | 4/9 |
| Angle | 5/10 |
| Depth | 8/12 |

The middle 80% of measured follow-ups spanned −34 to +36 cm laterally, 81–110 cm in height, 2.44–4.76 m/s forward, −12.8° to +12.2° in angle and 42–102 cm in bounce depth. The middle 80% of intervals between far contacts was 1.46–1.85 s. All 25 requests used the first switch option, 18 with the special brush and seven ordinary. Two replies missed the arm entirely. This small sample neither spans the entire reachable volume nor establishes a population reply rate of 99%.

## Verification

Separate native witnesses checked 3,940 controls per player and 72 contacts per player. The inherited repair note describes TT1505. Both roles here used the working adapter from the start. Run in a clean copy keeping the [protocol](target/protocol.json), assigned inputs and policy, with generated role files, replay and summary absent. Do not reallocate this deck.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
m=scripts.experimental.tt1507_new_target
.venv/bin/python -m "$m" run prior 0
.venv/bin/python -m "$m" run fixed 3
.venv/bin/python -m "$m" witness prior
.venv/bin/python -m "$m" witness fixed
.venv/bin/python -m "$m" report
```

[Results](target/summary.json) · [Ordinary replay](target/replay/prior.json) · [Target replay](target/replay/fixed.json) · [Runner](../../scripts/experimental/tt1507_new_target.py)
