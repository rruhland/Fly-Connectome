# CL900 · Remember the hand motion until both cameras see a new pause

[Protocol](PROTOCOL.md) · [Vision code](../../scripts/continual/support_relock.py) · [Results](results.json) · [Closed-loop plan](REPLAY.md) · [Player comparison](../../scripts/continual/support_relock_play.py) · [Tests](../../tests/test_active_ready.py)

**Still unsafe under hidden support.** Holding the [CL899](../cl899_support_history/README.md) warning until a new stationary lock removed all three false permissions with visible support. It preserved the original permissions when the person lowered the ball, paused and released it. The detector still mistook two hidden holds for releases.

## Fresh simulated observations

12 seeds each supplied the same five situations under varied camera rolls, wrist mounts and timing. No motor commands here. Compare [CL721](../cl721_identity_gap/README.md), permanent retention of any support warning, and clearing that warning only on a new stationary lock in both cameras. Check every remaining permission against its original timestamp. Parentheses count permissions between release and nominal arrival. No early permissions on genuine drops.

| Situation, 12 each | Original | Permanent | Clear on new lock |
|---|---:|---:|---:|
| Drop | 9 (7) | 9 (7) | 9 (7) |
| Lower 36 mm, pause, release at 480 ms | 10 (2) | 1 (0) | 10 (2) |
| Held descent at constant speed | 2 | 0 | 0 |
| Held descent at gravity speed, visible support | 1 | 0 | 0 |
| Held descent at gravity speed, hidden support | 2 | 2 | 2 |

Only two paused releases were recognized before nominal arrival. A usable start requires both sufficient evidence and time to act.

## Closed-loop regression

Rerun the [CL898](../cl898_active_ready/README.md) broad player with the revised detector in simulation. All 12 release trajectories and contacts matched exactly, including three missed releases in one room. All four supported descents stayed at the prepared targets. On 89812 the number of reads with a changed target fell from 53 to zero. This repeats development offers. The new observations above test visual decisions separately. No live guard or launcher changed.

[Room 0](replay-0.json) · [Room 1](replay-1.json) · [Room 2](replay-2.json) · [Room 3](replay-3.json)

Use the CL898 environment with the cached real-bouncing reference. Python CPU 90.86 s for the visual panel and 77.22 s for the regression, excluding Node.

```sh
python -m scripts.continual.native_batch support_relock 0 1 2 3
python -m scripts.continual.support_relock
python -m scripts.continual.native_batch support_relock_play 0 1 2 3
```
