# CL988 · How far can one flight lesson travel?

[Protocol](PROTOCOL.md) · [Control learners](../../scripts/continual/one_lesson.py) · [Replay](../../scripts/continual/one_lesson_score.py) · [Results](results.json)

**One flight lesson plus continuing visual transfer outscored the learner that kept updating from the ball.** Independent review identified that CL987's earliest-lesson comparator used only the wrist. Give it both channels and distinguish the information gained from seeing new setups from the information gained from a new ball flight.

| Learner | Pairs / through fourth | Active hits | Median longest | Mean absolute tilt |
|---|---:|---:|---:|---:|
| CL987, updates and one intermediate view | 25 / 17 | 92 | 2 | .56° |
| First flight only, one intermediate view | 22 / 16 | 84 | 2 | .80° |
| First flight only, recursive visual transfer | 26 / 21 | 100 | 3 | .47° |
| Latest outcome only, one intermediate view | 23 / 14 | 82 | 2 | .80° |

Reuse all 36 [CL987](../cl987_cross_view/README.md) starts and eight held descents. With recursive visual transfer, store each matched estimate for future use with either camera, including estimates already derived from another view. Never promote the fixed prior to a lesson. Each history starts empty. The one-flight learners keep seeing new frames and adapting their joint and steering models during play.

- On 16 subsequent wrist matches, continuing outcome learning gained three pairs without losing one over the one-step, first-flight learner. Hits 45 vs 32, nine extra without the best gain. Recursive transfer instead achieved 13 pairs and 47 hits vs 12 and 45. The original claim of an advantage from additional flight lessons fails this control.
- On eight first drops after a pause, recursive visual transfer achieved six pairs and 24 hits vs five and 17 for CL987. On eight immediate returns to the first setup, keeping prior outcome history helped vs replacing it, six pairs vs four, 20 hits vs 12. Four extra hits remain without the strongest gain.
- Across the panel CL987 gained one pair and displaced two vs recursive transfer. Active differences by history +2, 0, −5, −5. At 44.5 matched seconds each, measured turns/s 14.58 vs 14.99, rapid turns/s 2.11 vs 2.58 and median jerk/speed 649 vs 708. All missed the same five activations with no early or held play.

These are post hoc controls with the same two-second horizon and preparation assistance. Every alignment change in this panel had a potentially matching external scene. [CL989](../cl989_visual_updates/README.md) tests a break in that assumption.

Run `python -m scripts.continual.native_batch one_lesson 0 1 2 3` then `python -m scripts.continual.one_lesson_score` with CL987 dependencies. Only 21 of 132 trajectories needed new simulation. Replay the rest from exactly equal quantized preparations on the identical start, using each learner's own outcomes and independently reconstructing the permitted source of every correction. 121.32 Python CPU seconds excluding Node.
