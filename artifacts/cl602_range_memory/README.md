# CL602 · Recover early range before the wrist can see the ball

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/range_memory.py) · [Verifier](../../scripts/continual/range_memory_score.py) · [Evidence](results.json) · [Tests](../../tests/test_range_memory.py)

The wrist detector did not supply the required pair of sightings at external exposure ticks 2, 4, 6 and 8 on each weak view. There were no rejected intersections at those times. This locates the failure before triangulation. It does not distinguish occlusion, clipping and detector failure.

Estimate position from apparent size on the initial frame. For the simple projection add gravity displacement to this first estimate and project onto the current sight line. It assumes zero initial speed and a release synchronized with the first image. The fitted version uses a Gaussian prior on initial velocity and accumulates an anisotropic least-squares fit as observations arrive. Neither changes the motor or supplies a placement or height goal. Both switch off for the rest of the trial upon paired depth, a missing observation or after .2 seconds. The strong-camera runs transitioned to stereo on the second position. Checked exact inactivity on their modes and reissued all archived commands.

| Position estimate | A | B | C | D |
|---|---:|---:|---:|---:|
| Weak views unchanged | 1 | 1 | 1 | 1 |
| Fitted motion | 4 | 2 | 5 | 1 |
| Simple projection | 17 | 5 | 6 | 4 |
| Strong views unchanged | 14 | 16 | 15 | 16 |

First action changes occurred at tick 10. The simple method gained on every case, with twelve flights gained after removing the best comparison. It retained a substantial deficit vs the strong pair overall. The first projected run reached the six-second limit. Retire the fitted variant. Development findings only. [CL603](../cl603_range_cross/README.md) changes all combinations. Use the [CL524 settings](../cl524_wrist_exchange/README.md).

Run `python -m scripts.continual.native_batch range_memory 0 1 2 3`, then `python -m scripts.continual.range_memory_score`. Primary implemented and verified this study. Reported CPU seconds were 189.52.
