# CL998 · Keeping the arm and its cameras in motion across drops

[Protocol](PROTOCOL.md) · [Continuous plant](../../scripts/continual/session_play.cjs) · [Simulation and memory](../../scripts/continual/session_play.py) · [Replay](../../scripts/continual/session_play_score.py) · [Results](results.json)

**The learner with one flight lesson won three more pairs than the one that kept updating. All three losses were after returning to the original setup.** The updated calibration still beat a fixed level posture on these sessions. [CL999](../cl999_retrieve_view/README.md) tests whether choosing examples by appearance can preserve earlier knowledge.

Each of four sessions starts with one motion from CL636 table play scaled for the desk actuator using [CL758](../cl758_table_tool/README.md). Row index eight in each archive. This produces distinct initial positions, including shoulder travel near the three-degree limit. No table game is scored. Each branch begins from the same executed movement. After each attempt its own last command, actuator state, residual movement, base pose and blade flex determine the next attempt. No arm reset or new neutral photograph. Each external Ready request assumes clear space. Hold the existing command for ten reads and use five wrist frames taken from the actual pose, then reposition for one second and present a ball for half a second. The simulated release detector uses both cameras. Fixed deadlines end each trial after two seconds even if play is still open.

Play two drops on A, two after changing blade and wrist on B, then two back on A. End with a held descent. Also change external scene, placement, ball response and timing. All start with zero calibration and the same controller from [CL997](../cl997_continuous_ready/README.md). The two visual variants use the same relative wrist model from CL982. The updating filter replaces or blends its newest matching estimate with the latest optical lesson. The one-lesson learner propagates its first measured correction across later views without using additional outcomes for posture. Both continue within-drop adaptation.

| Posture memory | Pairs / through fourth on 20 later offers | Active hits | Pairs on first return to A | Absolute tilt on later offers |
|---|---:|---:|---:|---:|
| Updating filter | 7 / 5 | 39 | 0/4 | 1.35° |
| First lesson with visual updates | 10 / 7 | 47 | 2/4 | 1.06° |
| Latest measurement without matching | 6 / 5 | 34 | 0/4 | 2.32° |
| Nominal posture | 2 / 0 | 17 | 0/4 | 2.07° |

One successful cold start in four, four active hits total. All controllers missed 99802, 99812 and 99824. No early or held play. Each of the 24 actual wrist observations was usable by the filter and 21 drops gave an optical lesson. Relative to one lesson it lost 99819, 99826 and 99827 and gained none. On the first change both achieved two pairs and nine hits. Storing new outcomes helped less than preserving the old calibration in these short histories.

During 20.73 matched active seconds each, the filter vs one lesson produced 15.15 vs 15.43 measured turns/s, 2.07 vs 2.27 rapid turns/s, median speed 15.30 vs 15.49°/s and jerk per speed 682 vs 696. One second for recovery did not always suffice. With the filter, blade travel in the next 100 ms reached 1.12 mm on 99808 and 3.37 mm on 99818. Measured joint error at the start of those windows reached .017° and .516° respectively. See [CL1000](../cl1000_return_profile/README.md).

With CL997 dependencies run `python -m scripts.continual.native_batch session_play 0 1 2 3` then `python -m scripts.continual.session_play_score`. Rebuild histories, render the wrist observations, independently reconstruct corrections, replay the whole command train through each release and check matched poses and commands at startup. 434.31 Python CPU seconds for generation and final verification excluding Node. Repeating the verification after making it reusable gave identical results apart from timing and code hashes. Reference posture, assisted clearing, timing and passive opening remain. No physical or cross-skill claim.
