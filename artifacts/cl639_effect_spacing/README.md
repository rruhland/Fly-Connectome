# CL639 · Even exact effects were hard to execute

[Protocol](PROTOCOL.md) · [Intervention](../../scripts/continual/effect_spacing.py) · [Audit](../../scripts/continual/effect_spacing_score.py) · [Tests](../../tests/test_motor_bridge.py) · [Results](results.json)

Isolate prediction from execution. For the two diagnostic teachers only, use the same shot's actual rolling joint observations and command history to describe the effects to achieve. All other actors receive just the original cue and their current arm feedback. For short intervals, read a new effect at most four ticks away, with cumulative displacement measured from the original reference. All four keep the CL637 body regression and stop two ticks past forecast. The single predicted actor reproduces [CL637](../cl637_motor_bridge/README.md) commands, observations and awards exactly.

| Arm | Legal of 93 | Stable | Retained of 69 |
|---|---:|---:|---:|
| Rolling | 69 | 64 | 69 |
| Predicted single | 39 | 30 | 37 |
| Predicted short | 43 | 36 | 41 |
| Recorded single, diagnostic | 42 | 33 | 41 |
| Recorded short, diagnostic | 45 | 40 | 44 |

Twenty-five wins disappeared even with frequent hindsight labels. Neither short version met its improvement rule. Leave the spacing alone. The [CL640 audit](../cl640_follow_motion/results.json) records the separation time for every original win. In 24 of those 25 losses the ball left the racket after forecast plus two ticks. That is when the arm stops issuing motion. This retrospective association motivates changing what happens **after** the forecast. It does not identify the first contact time.

The new and rolling nominal players reissued 20,587 commands. Independent physics replay included the shifted trials. Run `python -m scripts.continual.native_batch effect_spacing 0 1 2 3` then `python -m scripts.continual.effect_spacing_score`. Primary implementation and verification. Recorded CPU 159.66 s.
