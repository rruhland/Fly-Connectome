# CL172 · Added joint motion displaced the blade

[Plan](PROTOCOL.md) · [Movement](../../scripts/continual/flex_drive.py) · [Trials](../../scripts/continual/drive_trials.py) · [Grader](../../scripts/continual/flex_drive_score.py) · [Results](results.json)

**Stop the faster flexion path.** It retained only four of 28 original contacts on 51 high misses. The nominal target was unchanged. Shoulder, elbow and wrist rates were increased together to drive through the ball. The realized posture differed sharply. On the three shared contacts in the separate archive, median absolute shoulder target error went from .029 to .127 rad. Only one shared contact remained in practice. These sets cannot support reliable general conclusions about speed changes.

| High misses | Practice (35) | Separate (16) |
|---|---:|---:|
| Hits with pan → faster flexion | 17 → 4 | 11 → 4 |
| Original hits retained | 1 | 3 |
| Legal with pan → faster flexion | 5 → 2 | 1 → 0 |
| Legal with lift → faster flexion and lift | 8 → 1 | 1 → 2 |
| Stable with either new movement | 0 | 0 |

Across all 155 earned shots there was no additional stable opportunity beyond the previous repertoire. Requiring the same target near contact did not ensure that the actual moving blade crossed it. This limits the interpretation of effects calculated from a static pose derivative. Check measured paths before fitting a controller for a new movement.

Native workers used 99.27 CPU seconds. Verify with python -m scripts.continual.flex_drive_score. The flex_drive module generates missing trial files in the CL161 environment.
