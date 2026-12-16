# CL372 · One table experience transferred to the first wrist-camera drop

[Watch all eight releases](first-drops.mp4) · [Plan](PROTOCOL.md) · [Simulation](../../scripts/continual/lesson_drop.py) · [Audit](../../scripts/continual/lesson_drop_score.py) · [Data](results.json) · [Tests](../../tests/test_lesson_drop.py)

**All eight releases with the learned wrist correction were still bouncing at two seconds.** Without a correction for the current mount, the same controller lost each ball after one flight. A fixed-size response to measured direction was equally effective on survival. Four of the eight prior table strokes were faults. No practice drops preceded these trials.

| Correction from the last table stroke | Total flights | Active at 2 s | Median first drift |
|---|---:|---:|---:|
| None | 8 | 0/8 | 60.4 mm |
| Learned late wrist term | 44 | 8/8 | 22.8 mm |
| Lateral error sign × .065 rad | 44 | 8/8 | 25.2 mm |
| Geometric impulse estimate | 43 | 8/8 | 16.9 mm |
| Geometric sign × .12 rad | 44 | 8/8 | 17.2 mm |

The learned term reduced first drift on all eight vs zero and on six vs the smaller sign control. It gained 18 flights after faults and 18 after wins vs zero. The larger sign control reduced drift relative to learned on seven of eight. All controls used the same centered white-ball drop, longer paddle neck, 124-degree simulated camera attached to the gripper and CL316 direct feedback. The external view in the movie is for spectators. Each flight count was independently reissued with image digests and contact checks. The movie shows the first, second and last rows, in real simulation time with a one-second hold after each comparison. Arm actions and ball markers in the two views are synchronized.

## Limits and setup

Use the first two contacted faults and first two legal returns from each changed CL371 grip, without selecting on measurement error. All eight produced optical measurements. They represent five distinct table launch IDs, repeated under different conditions. The first fault and win from each grip receive profile A and the next pair receive B. Each comparison starts from the same release seed within that row. With two seconds of observation, this test cannot distinguish longer-term survival. Neither physics profile was in the learner inputs.

| Multiplier or delay | A | B |
|---|---:|---:|
| Gravity | .935 | 1.055 |
| Ball mass | 1.09 | .925 |
| Paddle mass | 1.17 | 1.23 |
| Air drag | 1.14 | .89 |
| Actuator gain | .95 | .93 |
| Contact damping | .74 | 1.42 |
| Actuator delay in 480 Hz ticks | 1 | 2 |

The shared motor issues bounded commands each control tick. During bouncing the wrist view updates the predicted intercept and drives a designed rise and centering objective. The measured table velocity error changes the late wrist reference learned from CL366 teacher demonstrations. We manually carry that one component into the new task's resting angle. The strongest sign comparator uses a known magnitude within .01 rad of the actual twist. Both signs of one magnitude were tested. This shows a narrow, assisted transfer. It does not establish learning an arbitrary bounce skill from scratch, real hardware readiness, retention after learning during a drop, or an advantage for the precise learned magnitude.

Across 4,181 control ticks the 99th percentile was 1.87 ms for policy work and 72.20 ms including camera simulation. Four policy cycles and every camera-inclusive cycle missed 16.67 ms. Simulated physics waited. Native runs and replays took 374.41 CPU seconds and 104.15 seconds elapsed. Film rendering is separate.

Under CL161 settings run `python -m scripts.continual.native_batch lesson_drop 0 1 2 3`, then `python -m scripts.continual.lesson_drop_score`. To render the movie set `CL372_FRAMES` to an empty temporary directory, run the same batch with `lesson_drop_film`, then `python -m scripts.continual.lesson_drop_film join`.
