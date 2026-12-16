# CL300 · The shared controller learned to move, but simple feedback won

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/shared_reach.py) · [Trials](../../scripts/continual/shared_reach_trials.py) · [Results](results.json) · [Audit](../../scripts/continual/shared_reach_score.py)

One motor had 100 ms to reach a supplied encoder goal. It received the current posture and reference each tick, plus the remaining time. The same weights and rate limits applied to all scenes. All 32 trials per method were in native simulation. The evaluator obtained the targets from recorded motions. This isolates the ability to move. The policy saw no ball, impact goal, future command, or fixture identity. This study cannot count as learning either game.

Mean endpoint error across five joints in milliradians, lower is better.

| Controller | Table, 12 | Weaker table arm, 12 | Wrist drop setup, 8 |
|---|---:|---:|---:|
| Practiced and updating | 11.63 | 25.85 | 3.60 |
| Practiced and frozen | 11.22 | 25.67 | 3.64 |
| Shuffled displacement and updating | 77.62 | 79.49 | 18.02 |
| Cold and updating | 123.23 | 123.49 | 26.84 |
| Pace reference over remaining ticks | 10.84 | 26.44 | 1.42 |
| Move reference immediately to goal within limits | 3.07 | 18.97 | 2.22 |

Practice helped on every movement versus cold and shuffled labels. Immediate pursuit beat the online policy on all twelve ordinary reaches. Updates lost seven of twelve and saved one versus freezing on ordinary reaches. No benefit on weak motors. Stop pooled endpoint regression. Keep the simple feedback controls. The wrist setup tested mostly roll from a fixed release posture. Absolute errors across scenes reflect target size as well as control quality. The weaker arm shares the ordinary goals, which need not remain reachable. Replaying the original regular and wrist commands matched all six observed encoder steps in each case.

## What changed

The [GCSL buffer](https://github.com/dibyaghosh/gcsl/blob/master/gcsl/algo/buffer.py#L109) pairs goals from later in a trajectory with earlier observations and actions. [TT339](../tt339_achieved_inverse/README.md) used achieved joint targets on table strokes. Here one joint-relative readout shares across all axes, uses 103 table attempts and revises its parameters within a six-command movement, including when tested in the drop fixture. Each completed window teaches the command that preceded its achieved endpoint. A fit can average incompatible ways of attaining the same goal. Cold begins with zero coefficients, so it is a weak control. The paired simple controllers are essential.

The public reissue matched every rate in 1,152 decisions. Across 192 online calls, first commands averaged 150 µs, subsequent calls 229 µs and p99 was 817 µs with zero calls over 16.67 ms. Timing covers feedback and rate calculation only. No real camera latency, full game loop or hardware was measured. Simulation and setup used 15.86 worker CPU seconds. The initial harness stopped on a list conversion before scoring. The corrected harness also sets the strength change directly on the active arena and checks the torque limits.

Use the CL161 environment. Run `python -m scripts.continual.shared_reach_trials` in a scratch checkout to regenerate timing and recordings. Audit with `python -m scripts.continual.shared_reach_score`. Per-axis signed final errors and paired changes are in the results.
