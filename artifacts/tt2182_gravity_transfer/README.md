# Wrist-only bouncing under changed gravity

**The learner carried its table estimates through four unseen simulated physics combinations and achieved 13, 14, 12 and 3 consecutive flights.** The first three lasted to the 270-command cutoff. It dropped the fourth ball after 65 commands. All four historical table-tennis revisits matched their original commands, events, image digests and memory updates over 1,081 table commands.

The bounce branch uses one wrist camera. The table revisits use the same simulated attachment with wrist and external cameras. It starts with an encoder model and rebound estimate learned on table tennis, surveyed geometry, wrist registration, a designed oscillating controller and no prior bounce examples. The branch learns height response and tilt from play. The new component estimates vertical acceleration from 11 wrist observations after a detected reversal. These are simulations on the corrected attachment. There is no physical robot evidence or demonstration of learning the entire bouncing skill from scratch.

## Fresh panel

[TT2182](protocol.json) varied gravity from 0.86 to 1.14 of nominal, ball mass from 0.81 to 1.19 and drag from 0.81 to 1.25, with changes to air currents, servo response, friction and other contact properties. The actor received none of those settings. Each release used a new seed. Carry kept effective rebound and gravity across releases and played a hybrid table game after each. Reset began each release with table estimates. The fixed-gravity control also reset, learning rebound and tilt while keeping gravity at 9.81. [TT2183](../tt2183_cold_rebound/summary.json) added a comparison initialized at 0.5 instead of the wrist-derived table response 0.929. It retained identical camera and arm priors and the reset update rules.

| Profile | Carry | Reset | Fixed gravity | Cold rebound |
|---|---:|---:|---:|---:|
| AA | 13 | 13 | 13 | 1, drop |
| AB | 14 | 7, drop | 14 | 5, rim or underside |
| AC | 12 | 13 | 10, drop | 11 |
| AD | 3, drop | 0 | 0 | 1, drop |
| Reached ten | 3/4 | 2/4 | 3/4 | 1/4 |
| Lasted to cutoff | 3/4 | 3/4 | 3/4 | 1/4 |

Scores count consecutive verified flights from the first contact. Unmarked runs lasted to cutoff. On AD, reset and fixed gravity earned 14 and 13 later awards after an unqualified first rise. Neither gets a streak for them. Carry saved the first rise but lost the ball. **The fresh result does not establish a survival benefit from estimating gravity.** The fixed-gravity comparison reached ten on one more release than reset. Carry preserved all four table games, for six legal returns in total. Retention here is specific to these historical games.

## Measuring the first rise

The initial tests used awarded rises. With no first award on AD for reset and fixed gravity, the original comparison of first-rise means was unavailable. [TT2184](../tt2184_first_apex/summary.json) subsequently reissued each native command sequence through the next contact or termination and checked the prefix against the recorded events. It measured the highest ball center above the first impact directly. All 14 awarded first rises matched the referee. The two missing values were 38.93 mm. This follow-up does not change the original gates.

| Profile | Carry mm | Reset mm | Fixed gravity mm | Cold rebound mm |
|---|---:|---:|---:|---:|
| AA | 118.17 | 118.17 | 118.17 | 352.21 |
| AB | 140.13 | 91.47 | 91.47 | 290.71 |
| AC | 133.82 | 97.37 | 97.37 | 323.87 |
| AD | 49.74 | 38.93 | 38.93 | 264.88 |
| Mean absolute error from 120 mm | 26.51 | 33.51 | 33.51 | 187.92 |

The table prior helped avoid large overshoots in this comparison, although cold earned all four first awards. Carry improved mean first-rise error versus reset and added one ten-flight run. Four paired drops, including only three transitions, give limited evidence. A further panel should measure physical rise even on unqualified contacts from the outset and distinguish prior gravity from prior rebound.

## Development pilots

[TT2180](../tt2180_wrist_motion/summary.json) tested the TT1970 table motor response with online recursive least squares on TT2060 public histories. With four recorded command inputs, median vertical speed prediction error at the first two wrist reversals was 0.038 m/s from the online table prior vs 0.052 cold. Over 43 later reversals it was 0.046 vs 0.047 frozen and 0.038 cold. Updates improved only W and Y. No controller change from that test.

[TT2181](../tt2181_wrist_gravity/summary.json) applied the gravity update on the historical V/W/X/Y sequence, with no intermediate games. Consecutive scores were 13/14/13/13 vs 14/14/2/14 with the earlier height update. All four reached cutoff. X originally dropped at command 199. The development improvement motivated TT2182. The fresh panel above was more mixed.

## Reproduction

With `PYTHONPATH=.:src`, `MUJOCO_GL=egl` and BLAS, OpenMP and LP threads set to one, run `.venv/bin/python -m pytest -q tests/test_tt2160_deep_contact.py`. For regeneration in a separate checkout without these outputs, use `.venv/bin/python -m scripts.experimental.<module>` in separate processes.

- TT2180 has no arguments. TT2181 takes slot `3`.
- TT2182 uses `design`, `run carry`, `run reset`, `run static`, then `report`.
- TT2183 uses `run`, then `report`. TT2184 takes slot `0`.
