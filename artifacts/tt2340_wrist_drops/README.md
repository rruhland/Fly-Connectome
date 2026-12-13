# Wrist-only control under changing dynamics

## What can the wrist predict before a loss?

[TT2340](protocol.json) repeated eight earlier releases with the [TT2256 wrist scan](../tt2256_wrist_cross/fit.json). Each drop started from the TT1970 table motor estimate and TT1991 wrist rebound estimate, with TT2182 updates to tilt, height response and gravity. The controller is a designed bouncing skill. It received neither previous bounce examples nor the changed physics. These tests used the simulated corrected attachment with the wrist camera as the only live view during bouncing.

[TT2341](../tt2341_wrist_audit/summary.json) reissued all commands and measured ball position by offline native replay. Across 3,507 tracked samples on both policies' trajectories, registering the same optical detections with the new calibration reduced mean 3D error from 2.85 to 1.96 mm. Error fell on all 16 tapes. Ten consecutive flights still occurred on five of eight releases. AB recovered, AF regressed.

All four physical drops involved the handle. Eight commands before impact, the existing camera forecast put the ball over 30 mm behind the estimated blade center on all four losses and on one of 178 face contacts with a forecast. This retrospective comparison uses the actual impact time to line up measurements. The player has no access to that time. A forecast can persist while the ball is out of view.

[TT2342](../tt2342_depth_slide/protocol.json) added a displacement along a joint direction that moves the paddle in depth while preserving height and face angle to first order. It uses the surveyed kinematics at the starting pose. Two successive warnings move the target back by up to 24 mm at 3 mm per command. The code retains the target when the optical track restarts and releases it on a positive depth forecast with four observations. This clarifies the protocol's shorthand about reversal. The player does not wait for a detected contact. All rate, torque and joint limits stay in force.

| Historical first drop | AA | AB | AC | AD | AE | AF | AG | AH | Reached ten | At cutoff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original calibration | 13 | 7 drop | 13 | 0 | 14 | 13 | 15 | 4 drop | 5 | 6 |
| New calibration | 13 | 14 | 13 | 0 | 14 | 3 drop | 15 | 7 drop | 5 | 6 |
| New calibration and slide | 13 | 14 | 13 | 0 | 14 | 13 | 14 | 9 drop | 6 | 7 |

[TT2343](../tt2343_slide_audit/summary.json) verified unchanged prefixes and public triggers. The first changes on AF and AH were 22 and 15 commands before the original handle losses. AH eventually hit the handle again. AD reached the 270-command cutoff and earned 14 later awards but failed its very first rise, so the count from release is zero. The historical panel guided development.

## Four new simulated first drops

[TT2344](../tt2344_fresh_slide/protocol.json) assigned AI through AL before play. Gravity ranged from 0.89 to 1.12 times nominal. Mass, drag, stiffness, drive response and airflow also varied. The same five policies faced each release. All used the table-derived encoder response and wrist calibration. The learner saw only wrist imagery, encoders and references. Each trial started from zero bounce updates. The initial effective response was 0.92914 unless otherwise indicated.

| Player | AI | AJ | AK | AL | Ten flights | At 4.5 seconds | First-rise error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Online with slide | 13 | 15 | 13 | 14 | 4 | 4 | 22.29 mm |
| Online without slide | 13 | 15 | 13 | 14 drop | 4 | 3 | 22.29 mm |
| Frozen with slide | 7 | 14 drop | 7 | 13 drop | 2 | 2 | 22.29 mm |
| Online with slide from 0.8 | 13 | 14 | 13 | 14 | 4 | 4 | 14.63 mm |
| Online with slide from 0.5 | 1 drop | 2 drop | 11 | 2 drop | 1 | 1 | 175.03 mm |

[TT2345](../tt2345_fresh_audit/summary.json) checked 4,685 commands from public observations, native traces, uninterrupted flight indices and positive mechanical clearance. Mean absolute first-rise error includes every first contact against a 120 mm aim. AI and AK frozen continued after an unqualified eighth contact. They earned 12 and 13 awards respectively but each counts as seven. Frozen retains reactive control and freezes the tilt correction, gravity and rebound updates together. The difference supports within-drop adaptation on this panel. It does not isolate which update mattered.

The slide only fired on AL for the table-initialized learner. Without it, the ball hit the handle at command 263. All four still reached ten without the slide. The learned table rebound beat a weak 0.5 estimate, but the assumed 0.8 matched survival and had lower first-rise error. The study gives no specific advantage to the precise table estimate.

The four hybrid table revisits reproduced [TT1296](../tt1296_shared_revisit/summary.json) from each game's previous table checkpoint, including commands, image digests, events and table updates, earning 1, 1, 1 and 3 returns. The same attachment hosted both tasks. The switch is explicit, with separate task memories and distinct camera readouts. There was no wrist-only table revisit or real-arm test.

## Extending to twelve seconds

[TT2346](../tt2346_long_slide/protocol.json) extended every short run of both tied players. It reconstructed the first 270 commands using recorded public wrist observations, checked the encoders and servo targets against native replay, and resumed live wrist images on the same body without a reset. The actuator and contact witness covered all commands. [TT2347](../tt2347_long_audit/summary.json) reissued the complete histories including the original prefixes and verified the state at the transition.

| Online with slide | AI | AJ | AK | AL | Thirty flights | At 12 seconds |
|---|---:|---:|---:|---:|---:|---:|
| Table rebound estimate | 26 drop | 39 | 35 | 38 | 3 | 3 |
| Assumed 0.8 | 34 | 39 | 35 | 38 | 4 | 4 |

AI ended on the handle at command 548 with the table estimate. All seven other trials reached 720 commands. These are extensions of the same four releases. The 0.8 player did better by one run. The comparison is too small to establish a general advantage. All counts in this report are consecutive verified bounce flights from release. They earn no table-tennis rally credit.

## What helped the stronger player?

[TT2348](../tt2348_transfer_controls/protocol.json) locked two component removals after seeing the successful long runs. All controls use the same wrist calibration, surveyed body, slide, oscillator and 0.8 rebound initialization. The motor timing comes from applying the table encoder response to the stroke frequency. The resulting lead is 61.24 ms. The zero control omits that lead. Frozen retains it and disables the three online updates together.

| Historical comparison | AI | AJ | AK | AL | Thirty flights | At 12 seconds | First-rise error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Table timing with updates | 34 | 39 | 35 | 38 | 4 | 4 | 14.63 mm |
| Zero timing with updates | 34 | 38 | 4 rim or underside | 18 | 2 | 3 | 25.71 mm |
| Table timing frozen | 6 drop | 11 drop | 28 drop | 22 drop | 0 | 0 | 14.63 mm |

[TT2349](../tt2349_transfer_audit/summary.json) verified public commands, actuator digests, clearance and independently counted awards. Omitting motor timing changed the first stroke three to five ticks before contact. Freezing the updates changed commands after the first contact. On AL, zero timing earned 37 total awards with a break after 18. Frozen lost three balls to the handle and one to the table. Both components met the two-run criterion for this comparison. The controls were selected on known outcomes. Repeat on new assignments before generalizing. A fixed approximate delay remains an important control for the value of deriving the delay from table experience.

## Reproduction

Run the following from the repository root in a clean output tree with the parent artifacts present. Use the project environment with PYTHONPATH set to .:src and one thread each for BLAS, OpenMP and software rendering. The five trial modules each take `design` once and then `run 0` through `run 3` in separate processes. Each audit follows its corresponding trials.

| Trial module in scripts.experimental | Audit module and arguments |
|---|---|
| tt2340_wrist_drops | tt2341_wrist_audit 0 |
| tt2342_depth_slide | tt2343_slide_audit |
| tt2344_fresh_slide | tt2345_fresh_audit 0 |
| tt2346_long_slide | tt2347_long_audit |
| tt2348_transfer_controls | tt2349_transfer_audit |

[Regression tests](../../tests/test_tt2340_wrist_drops.py) use the saved records and require no new releases.
