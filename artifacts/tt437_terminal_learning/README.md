# Learning at the last missed ball of an earned rally

The direct SO-101 controller learned two movements from its own late mistakes. They extended the same eight-return practice rally to 23, then 26 consecutive legal returns. The far player physically returned 27 balls. An independent 42.24-second simulation reissued all 2,535 arm commands, reproduced every referee event and placement, and found zero penetrations in 20,275 CAD samples. The film runs at simulation speed. [Watch the full point](practice-rally.mp4) · [Physical replay](witness.json) · [Earned model](model.json)

| Stage on practice start 15386 | Arm returns | What changed |
|---|---:|---|
| Original coached pupil | 0 | Original measured point in the prior course |
| Reward-trained global feedback map | 8 | The G5 camera-and-encoder controller previously acquired this rally |
| First locally learned correction | 23 | Identical first eight returns. The ninth incoming ball now drew a powered reply |
| Second locally learned correction | 26 | Identical first 23 returns. The 24th incoming ball now drew a powered reply |
| Third lesson attempted | 26 | None of the 25 new signed alternatives returned the 27th incoming ball and drew a powered reply |

At each training fault the evaluator restored its real pre-receive snapshot to practice alternative direct joint commands on the same incoming physical ball. Ten opposite-signed axis probes estimated both the real reward difference and any observed increase in outward travel. A mixed correction used that information. A movement earned storage only if an uninterrupted game from the original launch reproduced the earlier controls and the new paid and powered return. The three lessons used 14, 14 and 26 physical branches including their unchanged controls. These are simulated training retries. The filmed player only reads stereo ball motion, encoders and its current command reference. It adds a smooth local correction keyed to these measurements and recomputes the next command at every tick. The first two learned responses both used negative base yaw and different signed elbow corrections. The first stored response did not activate at the second miss. [Practice, including every failed alternative](practice.json) · [Direct policy and training](../../scripts/experimental/tt437_terminal_learning.py)

## Does it help an unfamiliar game?

| Separately assigned complete games | Earlier controller | With both local corrections | Median before → after | Zero-return games before → after | Longer / shorter / tied |
|---|---:|---:|---:|---:|---:|
| First 12 central starts, G5 baseline | 34 | 37 | 3 → 3.5 | 2 → 2 | 1 / 0 / 11 |
| Next 24 central starts, G5 baseline | 78 | 64 | 1 → 1 | 7 → 6 | 1 / 3 / 20 |
| Twelve wider starts, G5 baseline | 11 | 11 | 0 → 0 | 7 → 7 | 0 / 0 / 12 |

The original coached pupil also played the first 12, scoring 30 with median two. On new start 12090 the local policy altered a legal opening, received a different next ball, and lengthened the point from one to four. On confirmation start 13962 a changed third legal stroke left the arm a different continuation and shortened its point from 16 to four. Across the 36 central starts the locally learned version scored 101 versus 112. The wider confirmation did not improve. Keep the local responses as practice knowledge for the next learner and retain the incumbent for unrestricted matches. A local intervention can rescue a novel game and also make an existing rally worse several strokes later. [All paired results, physically delivered coverage, misses, and inputs](results.json) · [Prospective confirmation protocol](confirmation/protocol.json)

The initial 12 starts came from an earlier unused planned panel. All 36 confirmation starts were assigned after the first result and before any confirmation game. Each condition used the same openings, independent continuously drawn requests to the powered far player, a single fixed clamped arm, and the native point-ending conditions. In the first panel the local corrections acted in four games. The practice and panel records are frozen teacher-free executions. The point count needed for unassisted, single-stream acquisition remains a separate question.
