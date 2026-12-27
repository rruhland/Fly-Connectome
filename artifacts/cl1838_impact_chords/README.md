# CL1838 · Rebound learning interfered with the return to table tennis

**Keep the existing motor.** Learning from public Desk 65 observations cut the table predictor's later height error from 2.937 to .866 ball radii. A cold model reached .712 and a scalar reached .709. On the return to table tennis the Desk updates made all 34 early predictions worse than skipping Desk. On separate simulated paddle films a bounded timing change altered 18 movements and gained zero powered lifts.

[Protocol](PROTOCOL.md) · [Optical learner](../../scripts/continual/impact_chords.py) · [Forecasts](results.json.gz) · [Diagnostic plan](DIAGNOSTIC.md) · [Reissue](../../scripts/continual/impact_chords_diagnostic.py) · [Diagnostics](diagnostic.json.gz) · [Plot](../../scripts/continual/impact_chords_plot.py) · [Tests](../../tests/test_impact_chords.py) · [Hashes](files.sha256)

![Observed rebound ratios and first-five table return errors after selective removal of Desk updates](transfer.svg)

## What the camera can teach

A ball can reverse between samples. The first rising chord can then include part of the descent. Take two positions preceding the first low, the low and the next point. Extrapolate the three successive chord slopes to the low's timestamp with downward acceleration 9.81 m/s² and a 20 mm radius. Divide speeds by the first extrapolated descent speed. Learn how the last descent and first rise ratios and their interaction predict a future ratio. That feedback comes from the chord from the issue point to the second subsequent frame, extrapolated back to the same timestamp. Grade predicted height on that frame before adding the feedback. No hidden collision data, task or apparatus identity enters the regression.

On the first 16 [CL909](../cl909_intercept_games/README.md) games, 137 incoming crossings yielded 128 targets at a subsampled 30 Hz. Acquisition by ridge regression gave .859 + .108 D − .067 R − .022 D R where D is last descent ratio minus 1 and R first rise ratio minus .8. Recursively learn deviations around that model. The online state per learner uses four prior coefficients, a 4 × 4 information matrix, a length-four vector and a count. No backpropagation. The [previous two-mark study](../cl1683_early_material/README.md) estimated energy from two rising points. Here the prediction uses just one rising point. [CL1103](../cl1103_gap_bridge/README.md) transferred apparent free-flight curvature.

All seven visible [Desk 65](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/optical.csv) targets (.269–.535) were below all 128 table examples (.616–.992). Simulated paddle targets spanned .514–.960. The table observations measure absolute vertical motion. Paddle observations measure gap to a moving blade in a side image. Scale, viewpoint, motion, blur, timing and materials can all change this apparent ratio. These ranges cannot identify physical restitution. In particular, the [open-source setups reviewed in CL1433](../cl1433_bounce_research/README.md) use distinct sensing rates and assumptions about contacts.

## Forecasts across arrivals

Each of eight [CL1813 histories](../cl1813_repeat_land/README.md) started separately from the same table fit. Desk used one history in order 51–58. All columns are mean absolute height error in held radii. Cold starts at .8 with zero slopes, scalar adapts only its .8 intercept, shuffled rotates the donor targets by one, and rise uses just the first rising chord and gravity. Frozen holds the table fit. The gain criterion required 10% improvement over each control on later predictions and positive advantage after omitting the best history or Desk drop.

| Window | Scored / offered | Carry | Frozen | Cold | Scalar | Shuffled | Rise |
|---|---:|---:|---:|---:|---:|---:|---:|
| Desk first | 1 / 1 | 4.142 | 4.142 | 4.058 | 4.058 | 4.344 | .920 |
| Desk later | 6 / 7 | .866 | 2.937 | .712 | .709 | .736 | .996 |
| Sim first | 8 / 8 | .909 | .909 | .829 | .829 | .909 | 1.904 |
| Sim later | 38 / 40 | .670 | .893 | .688 | .702 | .702 | 1.602 |
| Repeated setup | 23 / 24 | .604 | .941 | .635 | .664 | .661 | 1.499 |
| First B | 8 / 8 | 1.028 | .846 | .969 | .923 | .981 | 1.966 |
| Restored A | 7 / 8 | .477 | .787 | .539 | .575 | .519 | 1.524 |

Desk 53 had a forecast and no target. Sim 181311 never activated, and 181336 had no confirmed low. No imputation. The median lead from read to evaluation stamp was 45.18 ms on Desk and 43.25 ms in simulation. These are host or simulation stamps. True exposure times on Desk are uncertain.

The frozen table fit overshot every Desk label. Keeping only positive innovations learned nothing there. Negative-only updates accepted four, giving .818 later, against .866 with both signs. Carry beat cold on one of six later Desk predictions and 22 of 38 simulated ones. The simulated gain was 2.6%, below criterion even before omissions. Erasing the first rise input gave .899 and .664 on the two later panels. The data give little reason to preserve this learned dependence across skills.

## What to remove on return

After the seven Desk lessons continue through the eight other CL909 games with the same memory. Of 46 crossings, 44 provided targets. Shared updates produced 1.311 radii error vs .557 skipping Desk and .532 frozen. In the separate probe, start **each** of these games at the original post-Desk checkpoint and grade up to its first five visible targets. Two games had only two each. No game is independent of its own probe.

| Desk correction carried into each probe | With subsequent updates | Held through probe |
|---|---:|---:|
| Intercept and slopes | 2.994 | 3.749 |
| Intercept only | 2.606 | 3.272 |
| Slopes only | .612 | .636 |
| Neither, retain Desk information matrix | .359 | .357 |
| Skip Desk entirely | .401 | .357 |

The first four have identical information matrices. At the boundary we changed just the coefficient deviation, recomputing the right-hand side to match. The learned intercept decreased by .271. Removing it accounted for most of the recovery. Clearing the slopes too left a small apparent gain over skipping Desk, since the matrix reduced the effect of later table updates. **Simply freezing the table estimate achieved .357.** Retain this control in future tests of transferable uncertainty. This diagnostic used a known boundary and only examined table prediction. There was no new active table game.

## Did the learned difference reach movement?

On the 48 original active films feed the estimated extra flight duration into the existing rate motor at quarter scale, smoothly bounded at one read. Apply only from confirmed rise until the ordinary revision. That left 94 eligible reads across 46 offers. Each variant had its own encoder sequence and body updates. The cameras, expiry and cross-drop optical feedback followed the recorded player after divergence. Reproduced the original issued commands, measured pitch, contacts and all 13 timing grades at both heights before interpreting changes.

Changes count different issued tapes, all before the original second physical contact. Powers count consecutive rises starting there with upward paddle speed above 50 mm/s. Floors sum the minimum per offer with commands held fixed over ±10 ms at 1/600 s intervals. Turns are rapid pitch reversals, issued then measured. Shape and blank start with the motor's .55 intercept, with and without the three table slopes. Opposite reverses carry's timing shift. Later and earlier force a full read in each direction.

| Timing input | Changed | Powers 45 / 50 mm | Floors 45 / 50 mm | Turns |
|---|---:|---:|---:|---:|
| Ordinary | 0 | 77 / 74 | 71 / 68 | 36 / 42 |
| Carry | 18 | 77 / 74 | 71 / 65 | 36 / 43 |
| Frozen | 21 | 76 / 74 | 70 / 64 | 40 / 46 |
| Cold | 19 | 77 / 73 | 71 / 65 | 38 / 45 |
| Scalar | 19 | 77 / 73 | 71 / 65 | 38 / 45 |
| Shuffled | 19 | 77 / 74 | 71 / 65 | 36 / 43 |
| Rise | 2 | 77 / 74 | 71 / 68 | 37 / 41 |
| Fixed .8 | 20 | 76 / 72 | 71 / 64 | 39 / 44 |
| Shape | 8 | 76 / 73 | 71 / 67 | 38 / 43 |
| Blank | 9 | 76 / 73 | 71 / 67 | 38 / 45 |
| Opposite | 1 | 77 / 74 | 71 / 68 | 37 / 42 |
| Later | 27 | 74 / 72 | 68 / 62 | 52 / 45 |
| Earlier | 1 | 77 / 74 | 71 / 68 | 37 / 42 |

Carry changed 13 tapes vs frozen, seven vs cold and five vs shuffled. Shape changed nine vs blank. Across all variants there was no new 45 mm win over ordinary. Frozen lost the opening on 181332. Carry protected it, as did cold and shuffled. Later cost two openings and a third power. Carry and ordinary both earned 14 powers on first attempts, 38 on repeats, 13 at first B and 12 on restoration. Both reached one, two and three on 46, 23 and eight offers, median one, none reached four or eight. The lost higher floors were on 181307, 181331 and 181332.

Over the same active periods of 47 starts, mean RMS speed over the three pitch joints in °/s changed from 12.22 to 12.18 issued and 10.20 to 10.18 measured. RMS jerk per speed in s⁻² moved from 469 to 467 issued and 471 to 469 measured. Peak recorded travel over up to 500 ms after expiry stayed 2.506°. Eight records had shorter tails. This comparison does not assess full-arm settling, independent sensor feedback, hardware or safety. The reference player has previous bounce practice.

## Decision and reproduction

Reject the shared rebound correction. Before reusing the impact law, independently observe ball and face motion in comparable coordinates and test whether the task difference remains on new tracks. Compare frozen, information alone and full learning at the same exposures. Require actual nominal gains and preserved timing floors on responsive play before modifying any player.

From repository root in the [CL1725 environment](../cl1725_preparation_effect/README.md), check the archive with `sha256sum -c artifacts/cl1838_impact_chords/files.sha256`. Regenerate only in a disposable copy with the three outputs absent. Retain both plans, all earlier study inputs and the public Git object at aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91. Its optical CSV SHA-256 is in results.json.gz. All evidence came from historical development records. No sealed launches or hardware access.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 4 .venv/bin/python -m scripts.continual.impact_chords
taskset -c 4 .venv/bin/python -m scripts.continual.impact_chords_diagnostic
taskset -c 4 .venv/bin/python -m scripts.continual.impact_chords_plot
taskset -c 4 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_impact_chords.py
```

Final generation and verification used 71.25 CPU seconds including optical regeneration and 12 passing tests. Early inspection and drafts are excluded. The first draft mixed milliseconds and seconds when reporting lead and advanced the probe checkpoint across games. The retained files correct both issues and reproduce the independent restarts.
