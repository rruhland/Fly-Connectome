# CL1788 · Does the moving wrist still see the ball during a side-camera interruption?

**On four drops where one extra side detection previously rescued two lifts, measuring the entire orange streak recovered four wrist matches instead of one.** The method also matched five substitutes and just one original during eight natural side losses. Keep the centroid as an optical diagnostic. No change to the player, release checks or stop.

[Wrist images](wrist.png) · [Primary plan](PROTOCOL.md) · [Clock check](CLOCK.md) · [Follow-up plan](COMPONENT.md) · [Offline reader](START.md) · [Tests](../../tests/test_wrist_streak.py) · [Checksums](files.sha256)

![Wrist images for drops 178405 to 178408. The full orange streak matches all four original exposures and rejects the pictured substitutes.](wrist.png)

## One measurement at a time

Replay the 24 ordinary [CL1784](../cl1784_travel_play/README.md) simulated releases and four held controls. The entire original records matched, including all 2,100 controller reads and physical contacts. Independent detection reproduced 645 delivered wrist pairings through the examined clips. The first attempt to instrument the camera changed its random age jitter. Discard those runs. The corrected acquisition renders each passive copy with the original realized shutter, motion, background, sensor noise and MJPG encoding. It verifies the original decoded pixels bit for bit before each challenge. The wrist renderer integrates **three** samples per frame. This simplifies a real streak and may explain some small fitted circles.

The primary comparison is at the first side stamp of at least 200 ms. Twelve of 24 side marks were deliberately withheld. Restoring a genuine side mark helped most on 178405–08 in [CL1786](../cl1786_gap_cost/README.md). Also examine the next two stamps, which include eight natural side losses. Selections are for grading. Each clip runs through its third comparison. Only the paired wrist image received by that read can count. New measurements and diagnostic scores never enter the motor or delay expiry.

Use a stationary reference from the first 12 side deliveries and distinct accompanying wrist marks. Require the wrist stamp to be new, later than the last visible side mark from an earlier read, at most 50 ms old and within 40 ms of the current side stamp. The side anchor must be at most 120 ms old. Advance the last wrist chord to the **wrist** stamp with gravity, using 20 mm per paused radius. Learn its 2D residual from optical movement, displacement from pause, gravity term, encoder changes and their departure from the previous rate. The learner receives neither camera age nor contact, room, launch time or current side location. Train from 89 continuing downward steps on 24 [CL1774](../cl1774_landing_play/README.md) clips, then update within each four-drop history. Finish a whole host read before its lessons.

A match requires two downward steps of at least .4 paused radii, a measured center within .5 paused radii of the forecast, and a vertical streak equivalent to at least 1.1 paused radii of movement. Estimate streak length from the difference in vertical and horizontal variance of connected orange pixels. Length alone cannot sign motion. Compare the current delivered image with separate exposures that remove the ball, hold it fixed at the exposure midpoint, or displace it 20 mm up, down, left or right. Keep gripper motion and previous detector state intact. These interventions test appearance only. They need not correspond to feasible alternative drops.

## Primary result

Of 24 original wrist packets, 21 had marks, one of them reused. All 20 comparable centers moved down. Mean error in paused radii uses those same 20 marks. Counts use all 24 cases including abstentions. The last two columns use the combined center and streak check. Substitutes include 24 stationary, 24 absent and 96 moving cases.

| Prediction | Error | Original matches | Substitute matches |
|---|---:|---:|---:|
| Previous velocity | .887 | 4 | 10 |
| Gravity | .449 | 14 | 2 |
| Cold updating | .518 | 15 | 5 |
| Frozen practice | .367 | 17 | 2 |
| Practice reset each offer | .371 | 17 | 2 |
| Practice updated between offers only | .368 | 17 | 3 |
| Continue without encoders | .377 | 15 | 2 |
| Continue with encoders | .372 | 17 | 3 |

* Requiring the streak removed **18 stationary false matches** with the continuing model while retaining all 17 opening matches. One upward and two downward substitutions still matched. At 178405 the moving ball and its lower substitute both matched. At 178408 only the lower substitute matched. Two of twelve original held observations matched on unlaunched controls 178427 and 178428. The actual player stayed inactive.
* Frozen and continuing matched the same four of six first drops and 13 of 18 later ones. Continuing improved three over cold and displaced one, 178406. It beat cold on mean error after every single setup omission, but lost to frozen on four of six omissions. On the 12 deliberate gaps only six genuine matches remained. At the following two stamps across all 24 releases there were nine, then zero. The downward test cannot establish reversal.
* Adding 16 ms of hidden wrist age gave 20 matches, with two of the four important ones. Continuing gained 178420 and lost 178407 against frozen. Mean error on 22 comparable marks was .243 continuing, .241 frozen and .315 cold. On 178404, outside the deliberate gaps, a matched wrist exposure was **10.76 ms older** than the earlier visible side exposure. Its nominal counterpart was 5.24 ms newer. The host stamps did not change. This is simulated timing, measured by a separate grader.

## Follow-up on the four failures

The stationary object on 178406 had measured radius 27 px. In motion the detector returned 14 px and missed the other two following starts at this stamp. After seeing the initial results, we locked a separate test of the **largest connected orange region in the whole wrist image**. Require 300 pixels, then weight its centroid by positive red minus blue. Reuse the already committed forecast and previous original detector history for each independent comparison. The candidate detector has no predicted location. Rerender the 12 interrupted releases and four holds and verify all prior hashes. Also try the centroid only when the original detector returned no mark.

Each cell gives original matches / substitute matches. The six challenges per row include no ball. With the extra 16 ms age, test original exposures only. Held matches are undesirable even on the original image.

| Scored reads | Prior detector | Full centroid | Fallback only |
|---|---:|---:|---:|
| Four costly interruptions | 1 / 2 | 4 / 0 | 3 / 2 |
| All 12 interruptions | 6 / 2 | 8 / 1 | 9 / 2 |
| Eight later natural losses | 1 / 3 | 1 / 5 | 1 / 5 |
| Twelve held reads | 2 / 11 | 0 / 5 | 2 / 11 |
| All 12 interruptions, older wrist | 8 | 11 | 9 |
| Eight later natural losses, older wrist | 0 | 3 | 3 |

The full centroid gained 178406–08 and 178421, lost 178415 and 178423 and matched an upward substitute on 178423. The four important genuine errors were .071, .275, .305 and .051 radii. Removing this setup leaves **four of eight vs five of eight** with the old detector. On the next natural loss at 178407 even a stationary object matched. The centroid can find unrelated orange pixels on empty frames. No result supports automatic reliance on this detection. A useful replication would test denser shutter integration, moving clutter and an independent perpendicular view during reversals.

## What can be checked on existing records?

[Offline instructions](START.md) · [Local reader and synthetic example](wrist-clock.zip) · [Plan](OFFLINE.md) · [Numeric results](clock.json.gz)

The separate audit measures the wrist stamp lead over the previous visible side stamp on a recorded missing side detection. Across the 20 interruptions and natural gaps, 15 had distinct wrist marks with usable clocks. With extra age, 13 did. All of those exposures were later in this simulation. Subtracting an illustrative 32 ms made two and three respectively appear earlier. The reader rejected all four unlaunched records. These are numeric projections of simulated observations. The public Desk 65 extracts do not supply the independently dated wrist coordinates or images required to check this result.

## Reproduction

[Acquisition](../../scripts/continual/wrist_streak_images.py) · [Streak](../../scripts/continual/wrist_streak_pixels.py) · [Observer](../../scripts/continual/wrist_streak.py) · [Grading](../../scripts/continual/wrist_streak_score.py) · [Results](results.json.gz) · [Centroid](../../scripts/continual/wrist_streak_component.py) · [Comparison](../../scripts/continual/wrist_streak_component_score.py) · [Follow-up results](component.json.gz) · [Figure](../../scripts/continual/wrist_streak_plot.py) · [Reader](../../scripts/continual/wrist_streak_clock.py) · [Packaging and checks](../../scripts/continual/wrist_streak_review.py)

Run from the repository root with Python 3.12.14, NumPy 2.5.4, OpenCV 4.12.0, Matplotlib 3.11.2 and Node v24.19.0 in the [CL1725 environment](../cl1725_preparation_effect/README.md). Existing outputs are checked in place. Remove the two image acquisition commands for a fast replay from stored measurements. No camera, physical device, private record, launcher change, sealed roster or qualification.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -B -m scripts.continual.wrist_streak_images
.venv/bin/python -B -m scripts.continual.wrist_streak_score
.venv/bin/python -B -m scripts.continual.wrist_streak_review
.venv/bin/python -B -m scripts.continual.wrist_streak_component
.venv/bin/python -B -m scripts.continual.wrist_streak_component_score
.venv/bin/python -B -m scripts.continual.wrist_streak_plot
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_wrist_streak.py
sha256sum -c artifacts/cl1788_wrist_streak/files.sha256
```

Recorded acquisition, scoring, packaging and figure generation used 304.89 CPU seconds, including 194.21 for the original replays and 106.09 for the second pass. This excludes tests, debugging and discarded pilot replays. Twelve tests passed, including independent grade reconstruction, packet timing, label isolation, archived input hashes, detector geometry and the packaged reader.
