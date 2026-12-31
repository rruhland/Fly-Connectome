# CL2122 · Let measured movement teach the next round of virtual practice

[Explore all 18 recorded movements](recordings.html) · [Read the plan](PROTOCOL.md) · [Evaluation split](ROSTER.md) · [Decision](decision.csv)

**Feedback from each completed movement changed how the simulated arm played later drops.** With 9 ms of extra delay on each simulated write, the table-initialized learner earned consecutive powered returns on 13 offers vs nine for [CL2092](../cl2092_ready_clock/README.md). It preserved all nine pairs but lost two openings. On 96 different releases with a change in arm response, it lost two pairs. Learning from a cold body model matched or beat the table prior on pairs in every projected panel. Keep the offline bridge for diagnosis. Do not promote this controller.

## See the arm and its prediction

Download [recordings.html](recordings.html) and open the single file locally. Pick a recording and joint, then move the cursor along the trace. Recording 52 starts with a large shoulder request. The measured shoulder initially moves the other way and later reverses under a nearly unchanged target. Neither model captures the whole motion. A still reading cannot certify a still blade.

The viewer starts with the [CL1985](../cl1985_echo_rate/README.md) table response. It drives a [CL2003](../cl2003_body_mirror/README.md) model with the **actual acknowledged targets** from [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65). It displays all 395 closed measurement intervals across 413 readings. It updates after each of 15 complete attempts and skips interrupted recordings 45, 55 and 58. On the last eight, 2.213 counts of average absolute position error vs 4.008 with the table response frozen. With the measured body in practice, the first three choices were Table, Faster response, Faster response. After recording 44 the earlier desk alternative led for the rest of the history. These practice scores measure simulated, unrelated drops. These scores played no part in the real movements.

A [separate historical forecast comparison](weights.json) follows CL2003 and uses every published valid interval, including prefixes from interrupted recordings. The offline 41–50 calibration also uses the published portion of 45. The viewer and subsequent Ready updates use the stricter rule above. Predictions are for one nominal 33.33 ms interval after the current read. No future measured timestamp or encoder value chooses the prediction. The next real sample supplies the test value. In the 197 later intervals, average error was 2.200 updating from table, 2.213 cold, 2.249 with targets misdated one interval early, 2.367 freezing after 41–50 and 4.008 frozen at table. Around target direction reversals, 2.418 vs 4.186 frozen at table.

The [individual reversal check](speed.json) reproduced the count of six observed shoulder changes of direction in [CL849](../cl849_shoulder_exposure/README.md) with two or more counts in each direction. The learned model **predicted none** and added one elbow and one wrist reversal. On unchanged pitch targets the measured shoulder / elbow / wrist traveled 67 / 60 / 45 counts in total. The model predicted 48 / 60 / 68. During intervals without a write, measured travel was 44 / 43 / 33 vs 27 / 42 / 42 predicted. Forecast error alone overstates the agreement that matters for fast braking.

## How practice changes the next attempt

1. The first attempt in each room uses the existing CL2092 rate control and neutral reference. The field samples the three pitch encoders at the consuming read. The old target stays effective until acknowledgment, including retained targets and reads that observed no movement. No unobserved return-to-neutral motion is supplied as data. Each offer assumes a separate supervised, settled restart.
2. After a valid attempt, fit signed step responses to measured positions by recursive least squares. Positive and negative changes share the final gain. Each change contributes from its logged acknowledgment time. The model used for forecasting stays frozen throughout the attempt. For practice, sample the fitted curves at 30 Hz using a running estimate of median acknowledgment delay. This approximates the response between observations. It does not recreate the real motor or model blade sway from encoders alone.
3. In a separate simulator, replay 96 independent training releases on this updated model with each of seven feedback laws. Keep the same practice releases each round. Select the highest mean practice score. The alternatives add 36 coefficients to the original joint feedback. The [offline acquisition](../../scripts/continual/motion_school122_fit.py) used six runs of 96 generations × 18 choices including two diagnostics × 16 installations, 165,888 simulated trajectories. It varied arm response across runs, rewarding successive upward strikes, clearance and smooth movement. Practice uses a simplified side projection, the original flexible mount and empty CL1992 history. Its synthetic reward and simulated states never come from the evaluation room.
4. Only the chosen coefficients and the player's own previous public memory enter the next encounter. The [readout](../../scripts/continual/ready_clock92.py) has no simulator, clock forecast, scripted movement, setup key or planner. It uses the rolling two-camera marks, encoders and receipts. CL1992 continues learning the apparent rebound and joint timing, except in the fully frozen comparator. The actor has substantial previous bounce training. The table and cold labels refer only to the starting response model. No zero-shot skill, table retention or physical improvement claim.

The simulated controller updates the body even if there is no usable optical turn. An interrupted attempt cannot update later Ready history. The offline training step is outside the active control loop. Each update runs 672 short virtual trajectories. On a warm single CPU the measured-response update plus virtual practice took a median 155 ms and at most 193 ms over the 15 completed public recordings. Across 1,526 active predictions, median 0.108 ms and p99 0.451 ms for the public rate and observation code. These are process times. The latter exclude image generation, detector work, bus communication and receipt processing. No real-time guarantee follows.

## What transferred

The same eight historical releases recur across eight interpretations on the two projected desk panels. Each uses the CL2092 reactive wait, refreshed side and wrist snapshot and measured 51–58 active schedules, including stage substitutions, extensions and faults. Only the delayed run adds 9 ms at writes. The new panel has 12 rooms of eight independent releases, with altered optics and fitted dynamics, a change and write delay on offers five and six and restoration on seven and eight. Two historical rooms also use paired synthetic 640 × 480 MJPG cameras. All offers and waits are in the denominator.

Numbers count openings / pairs / triples / fours. A powered opening requires the second impact, local blade speed above 50 mm/s, and at least 45 mm of both rise and separation at the same time before expiry. Later impacts must pass consecutively. No trajectory reached eight. The last column covers only the first two historical models.

| Practice and response | [Desk 64](desk.json) | [Delayed 64](delayed.json) | [Change 96](change.json) | [MJPG 16](render.json) |
|---|---:|---:|---:|---:|
| CL2092 updating | 44 / 11 / 4 / 0 | 44 / 9 / 1 / 0 | 71 / 25 / 11 / 4 | 9 / 0 / 0 / 0 |
| CL2092 frozen | 42 / 6 / 2 / 0 | 38 / 3 / 0 / 0 | 74 / 25 / 10 / 5 | 7 / 0 / 0 / 0 |
| Table response fixed | 33 / 1 / 1 / 0 | 31 / 1 / 0 / 0 | 60 / 18 / 3 / 1 | 5 / 0 / 0 / 0 |
| Table then update | 40 / 12 / 3 / 1 | 42 / 13 / 2 / 0 | 73 / 23 / 11 / 5 | 8 / 1 / 0 / 0 |
| Earlier desk calibration fixed | 44 / 11 / 3 / 0 | 43 / 9 / 0 / 0 | 72 / 24 / 7 / 3 | 9 / 1 / 0 / 0 |
| Earlier desk then update | 43 / 14 / 3 / 0 | 42 / 12 / 1 / 0 | 71 / 24 / 7 / 4 | 8 / 1 / 0 / 0 |
| Cold then update | 41 / 16 / 2 / 0 | 41 / 13 / 1 / 0 | 73 / 24 / 8 / 4 | 8 / 0 / 0 / 0 |
| Receipt time one read early | 41 / 15 / 3 / 0 | 41 / 12 / 1 / 0 | 69 / 25 / 9 / 5 | 8 / 0 / 0 / 0 |

* On ordinary desk timing, the calibrated learner changed 49 issue histories compared with freezing the same initial body. Every change reached a different sampled encoder. It gained three pairs, lost none and still led by one after omitting the strongest group. One opening gained, two lost. Compared to CL2092, four pairs gained, one lost and a triple lost. All first offers matched. On eight first offers and eight second offers, CL2092 and both updating variants each earned one pair in each window.
* Beginning from the table response changed 51 command histories and all 51 measured trajectories against CL2092. Ordinary timing gained two pairs and lost one, with four displaced openings. Dropping the best room reversed the pair advantage. Under delayed writes all four pair gains were concentrated in the final two rooms. Omitting either left two gains. The same delay also exposed two lost openings. At 50 mm there were 13 delayed pairs vs six for CL2092. At 25 mm there were 20 vs 16.
* Against a practice model held at the table response, updating from the table gained 11 pairs with no displacement on ordinary timing and 12 with no displacement on delayed timing. The unchanged table response always selected the table alternative after the first lesson. This is a weak comparator. Cold and deliberately misdated inputs often worked as well. The evidence supports correcting a poor model more strongly than transferring a unique table skill.
* In the 96 new trials, changing the training model from frozen table to table updating gained eight pairs and lost three. Against CL2092 the latter gained one pair and lost three, with one extra fourth. Pair counts before / during / after the response change were 13 / 4 / 6 vs 15 / 4 / 6 for CL2092. The second offer in each room gave two pairs vs three. Both scored 112 total returns vs 116 with CL2092 frozen. Median one for all eight conditions. Wrong timing produced the longest single run, six. On offers five and six, 24 delayed attempts per condition, both the body and the receipt timing changed. This tests a combined shift.
* On rendered pairs, 15 of 16 activated. The table response changed 13 issue histories vs CL2092 and 13 of these produced a different sampled encoder. The comparison gained 0 openings and displaced 1. At 50 mm the table learner / calibrated learner / CL2092 earned 0 / 0 / 0 pairs. Both rendered rooms use constant restitution. These data cannot validate the projected gains concentrated in other, speed-dependent rooms.

### What the alternatives could change

The [single-offer diagnostic](DIAGNOSTIC.md) reissued each law on the same CL2092 prior history. [All seven](alternatives.json) combined in hindsight could have opened 47 times and earned 16 pairs and five triples. The coupled alternative alone earned 42 / 15 / 1. Calibrated practice on the earlier trajectory earned 41 / 14 / 2. Its own changed trajectory gave 43 / 14 / 3. There is limited headroom in choosing among these alternatives, especially for later sustained contacts.

[Contact audit](impact.json). All four new ordinary pairs with the calibrated learner vs CL2092 reached a third contact that CL2092 missed. These third contacts had upward blade speeds of 220–313 mm/s and simultaneous rise and clearance of 56–90 mm. On delayed timing two of the four gains from the table learner came from recovering a missing third impact. Two raised the third return from 40.2 and 41.6 mm to 55.4 and 76.7 mm. The two lost openings fell short at 43.3 and 44.8 mm. These changes are from different interpretations of very few drops.

The inherited grade allows coasting up to the simulated interruption. Cutting the evidence at the **last acknowledgment** on every interrupted attempt reduces ordinary CL2092 / table / calibrated pairs from 11 / 12 / 14 to 9 / 11 / 13. On delayed timing the counts go from 9 / 13 / 12 to 8 / 12 / 11. This sensitivity changes no learning.

### Motion through the hold

Mean motion on the same two-second, 30 Hz grid, including stationary periods. The two speed columns use RMS rad/s. Jerk divided by speed uses s⁻². The last columns give rapid measured reversals per second and measured joint-space travel in nominal counts during 500 ms after expiry. Pan and roll were held, the gripper was fixed. The score files also give individual-axis motion and travel outside the start-to-end hold range.

| Timing and player | Issued speed | Measured speed | Issued jerk/speed | Measured jerk/speed | Reversals/s | Hold travel |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary CL2092 | .224 | .178 | 690 | 525 | 4.59 | 7.84 |
| Ordinary table updating | .226 | .185 | 651 | 508 | 4.33 | 9.57 |
| Ordinary calibrated updating | .211 | .171 | 690 | 491 | 3.72 | 5.97 |
| Delayed CL2092 | .224 | .180 | 688 | 520 | 4.65 | 9.07 |
| Delayed table updating | .208 | .170 | 693 | 496 | 4.04 | 5.53 |
| Delayed calibrated updating | .199 | .167 | 736 | 522 | 4.41 | 5.12 |

The ordinary calibrated learner reduced measured jerk per speed from 464 / 563 / 471 to 424 / 544 / 415 across shoulder, elbow and wrist. Slower movement contributed. The delayed comparison raised the elbow measure from 559 to 606. The worst whole-arm hold still traveled 37 counts on delayed timing. Encoders changed across 103 of 222 retained-target intervals on ordinary calibrated trials. The reference can be stationary while the physical system keeps moving.

## Offline review and next attended evidence

From the repository root in the project environment, run the [numeric reader](../../scripts/continual/motion_school122_review.py) on the included simulation. To review already saved local copies, use the second form with plain file names in chronological order. Only the public example files were tested. The review requires the repository, previous fitted artifacts and a C++17 compiler. Keep any local files and reports private.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl
taskset -c 2 .venv/bin/python -m scripts.continual.motion_school122_review demo
taskset -c 2 .venv/bin/python -m scripts.continual.motion_school122_review review artifacts/cl1952_field_receipts/example 001.json 002.json 003.json
```

[Example report](review.json). On the second CL2092 example the newly selected readout changed 12 of 34 overlapping proposals. It learned only from logged issues. These are comparisons on fixed histories. A different proposal cannot prove an alternative outcome. The files must share a stable held reference, calibration and recording type. Replaying an incomplete sequence cannot establish the number of missed offers.

A later attended study would need explicit authorization, separate release and clearance supervision, original waiting images and completion times, all acknowledged targets and encoder motion through the final hold. Include missed offers and interruptions. The CL2092 trigger previously fired on every moving supported ball in its eight-case challenge. Nothing here authorizes motion or verifies a safe stop. No hardware, live launcher, setting, private input, protected launch or earlier player changed.

## Reproduce

[Source](../../scripts/continual/motion_school122.py) · [Simulator and split](../../scripts/continual/motion_school122_panel.py) · [Independent audit](../../scripts/continual/motion_school122_verify.py) · [Tests](../../tests/test_motion_school122.py) · [Checksums](files.sha256)

Use the environment above. The modules check stored evidence. For new runs use a separate checkout with generated CL2122 files absent and retain all three protocol Markdown files. CPU counters and dependent hashes may differ.

```sh
taskset -c 2 .venv/bin/python -m scripts.continual.motion_school122_fit
taskset -c 2 .venv/bin/python -m scripts.continual.motion_school122_panel desk delayed change render
taskset -c 2 .venv/bin/python -m scripts.continual.motion_school122_score desk delayed change render
taskset -c 2 .venv/bin/python -m scripts.continual.motion_school122_choices
taskset -c 2 .venv/bin/python -m scripts.continual.motion_school122_impact
taskset -c 2 .venv/bin/python -m scripts.continual.motion_school122_view
taskset -c 2 .venv/bin/python -m scripts.continual.motion_school122_speed --measure
taskset -c 2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_motion_school122.py
sha256sum --quiet -c artifacts/cl2122_motion_school/files.sha256
```

Reissued 76,664 decisions over all roles and checked 1,597 simulated paths. Every baseline desk and MJPG history matched CL2092 exactly. The independent practice check reproduced 4,382 active steps over 168 trajectories, including the three clearance grades. All 18 tests passed. Browser testing used the literal self-contained page in Chromium with network access off. All 18 attempts and three joint selections worked at desktop width and the chart also fit a 380-pixel viewport. Direct file navigation was blocked by this environment’s browser configuration.

Production counters total 905.37 CPU seconds across fitting, trials, audits and review. They exclude compiler children, setup outside the timers, tests, development checks and browser work. An initial audit compared in-memory tuples to JSON lists. Normalizing that comparison resolved it without changing the generated histories.
