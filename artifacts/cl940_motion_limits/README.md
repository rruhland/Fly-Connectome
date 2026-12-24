# CL940 · Shoulder lift fell behind well before the high ball arrived

[Protocol](PROTOCOL.md) · [Trace instrumentation](../../scripts/continual/motion_limits.py) · [Results](results.json) · [Joint traces](movement.npz) · [Tests](../../tests/test_motion_limits.py)

All 448 nominal [CL939](../cl939_track_teacher/README.md) movements reached the intended time. No speed, clearance or other early termination explained the zero early contacts. One early attempt ended for clearance **after** its target. The rest expired. Reissued every command batch and matched the contacts and legal awards. The controls are all 41 successful CL914 high follow-ups from the first inward packet, replayed to first touch.

| Movements | Count | Contacts | Median absolute shoulder error | Median five-joint error norm |
|---|---:|---:|---:|---:|
| Earlier region | 224 | 0 | .621 rad | .679 rad |
| Earlier, best model cost | 7 | 0 | 1.041 rad | 1.041 rad |
| Usual region | 224 | 26 | .060 rad | .065 rad |
| Usual, best model cost | 7 | 2 | .073 rad | .082 rad |
| Prior successful high strokes | 41 | 41 | .031 rad | .049 rad |

For the earlier region the signed median shortfall was also .621 rad, about 36°. Measure reference at the end of the preceding command minus measured joint angle at the last whole control time through target. The first two sets are correlated proposals on seven launches. Different targets and postures preclude inferring that removing shoulder error alone would have returned the ball. CL907's speed prior anticipated a limit, but nominal travel depends on posture and direction.

Each array row in movement.npz follows the result order. First five columns are pre-command joints and last five the reference being applied that cycle, in radians. NaNs beyond termination are missing. The diagnostic instruments the practice rollout through a scoped compilation hook. Simulator termination metadata and teacher target times are evaluator-only.

Run `python -m scripts.continual.motion_limits`. Recorded CPU 20.54 s.
