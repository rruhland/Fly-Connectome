# Teaching a correction to the same direct controller the teacher starts from

On sixteen assigned points, the corrected direct arm returned every playable opening and reached a median of four legal returns. The qualified TT478 opponent physically answered all 82. The longest was 17 returns on a previously unseen compact start. On exactly that start the earlier TT458 arm made zero and the teacher's direct base made one. Independent native replay reproduced all three scores and every ball event, with zero geometry penetration. [Watch the base and corrected arms at original speed](seventeen-returns.mp4) · [Independent replay](native-best.json)

| Same 16 full ordinary points | TT458 | Teacher’s direct base | Base plus learned correction |
|---|---:|---:|---:|
| Total legal returns | 12 | 52 | 82 |
| Median | 0 | 2 | 4 |
| Failed playable openings, out of 14 | 9 | 3 | 0 |
| Median compact / lateral | 0 / 0 | 2 / 1 | 5 / 3.5 |
| Best | 4 | 14 | 17 |

The original teacher starts from an older learned map of camera observations and encoders to a desired joint position. That map was built from 14,757 observations around 289 mentor returns. It includes a preselected ready pose and an incoming-ball gate. We restored the map directly. From the twelve TT476 demonstrations, we then learned the difference between that base output and the joint position the teacher requested at the same instant. We first reproduced the teacher's archived base reference exactly on 2,398 checks. Across all 117,026 teaching clocks, the teacher modified the base target on 38,122.

Every 60 Hz control tick the new controller uses its observed ball, joint position, joint movement and servo lag to estimate a correction using locally fitted linear regression. It sends one signed joint command under the physical actuator limits. The near player runs no trajectory search, queries no teacher, and has no access to future ball states. This is supervised, non-backprop acquisition followed by frozen evaluation. Mean inference cost in these points was 0.13 ms per tick for the base and 0.58 ms with the correction, excluding rendering, simulation and the far player's compute.

Relative to the very same base, ten held points lengthened, four shortened and two tied. A second independently assigned 24-start cohort measures whole streaks across won points and separately rechecks retained skills. [Complete scored tapes and assignments](results.json) · [Training sources and base parity](training.json) · [Full streak comparison](../tt489_direct_streaks/README.md)
