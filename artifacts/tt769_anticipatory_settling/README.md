# Earlier arrival at the same reference had little effect

An independent review found accurate early estimates of the incoming lateral position, and larger joint tracking errors at cue on some wide faults. TT553 is already turning the arm before that cue. Can we help by reaching the same reference sooner?

Grant the last eight preparation ticks knowledge of the original future reference at onset. Move there as fast as the command limit permits on the yaw joint or on all joints. Also test moving at the last possible moment. Keep the same final reference and TT754 movement from onset onward. This is a diagnostic using hindsight on historical TT754 and TT756 approaches projected outside 29 cm at +6 with at most 12.2 ticks remaining. It is not a deployable prediction or a general test of anticipation.

| Nominal preparation | Legal / 52 | Saved | Lost | Median joint error at onset, rad |
|---|---:|---:|---:|---:|
| Original | 42 | 0 | 0 | .301 |
| Early yaw | 40 | 1 | 3 | .300 |
| Early all | 43 | 6 | 5 | .293 |
| Late all | 41 | 5 | 6 | .317 |

Stop. Even a known final reference was insufficient to reduce tracking error by 25%. The original nominal score agreed with 46/52 actual awards. Native TT754 made 40. The study used 7.58 CPU seconds after setup.

[Protocol](protocol.json) · [Report](summary.json) · [Code](../../scripts/experimental/tt769_anticipatory_settling.py). Run `python -m scripts.experimental.tt769_anticipatory_settling run`.
