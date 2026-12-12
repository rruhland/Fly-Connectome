# Retaining a wrist track through occlusion

**Keep TT1416 experimental.** It reduced large tracking errors on the historical wrist motions. It also supplied uncertain predictions when the previous player had withheld an estimate. On four matched historical games it lost one of the two starts that had reached the cutoff.

## Why the old fit failed

[TT1415](../../scripts/experimental/tt1415_tail_history.py) reissued both sets of four TT1374 games. All wrist RGB hashes, ball states and events matched. Its [public packets](../tt1415_tail_history/observations.json.gz) contain the encoder-derived camera poses, orange silhouettes and ordinary optical fallback. [TT1417](../../scripts/experimental/tt1417_tail_review.py) reproduced every original TT1371 estimate before comparing the change.

On 13260 the last useful exposure before the bounce was tick 64. A single pixel at 66 and missing detections at 68 and 70 left 133 ms between usable rays. At tick 72 TT1371 cleared its history because the gap exceeded 120 ms. Its previous fit expired at 145 ms. From tick 73 the player relied on a fallback still estimating descent while the ball was rising. At tick 79 the position error reached 268 mm. A fresh four-ray fit arrived at tick 82.

[TT1416](../../scripts/experimental/tt1416_occluded_arc.py) keeps a fitted crossing and its supporting rays together for up to 240 ms after the last fit, subject to the original approach and time bounds. It uses the same wrist observations, learned optics, impulse prior and least squares. This preserves eleven rays at tick 72, allowing a new fit immediately. At tick 79 the error was 16 mm on the same motion. An approach with no fitted crossing gets no extra extrapolation.

## Fixed motions

All incoming control ticks in the original scoring window are included across all deliveries. Error columns compare only estimates available from both algorithms on identical images. The two TT1374 rows differ in the recorded arm commands. Both compare TT1371 with TT1416. These are retrospective experiments after inspecting the errors.

| Archived arm motion | Estimates, old → new | Common ticks | 90th percentile position error, mm | 90th percentile velocity error, m/s |
|---|---:|---:|---:|---:|
| TT1374 planes | 92 → 101 of 107 | 92 | 167.3 → 61.6 | 1.284 → 0.336 |
| TT1374 look | 94 → 98 of 102 | 94 | 37.0 → 26.4 | 0.333 → 0.330 |
| TT1345 | 68 → 68 of 103 | 68 | 30.5 → 30.5 | 0.610 → 0.610 |
| TT1349 | 106 → 114 of 118 | 106 | 26.3 → 26.3 | 0.302 → 0.302 |

Low visibility here means at least 100 ms since a component of five or more pixels, or none yet. On the TT1374 planes motion, both algorithms agreed on all 11 previously estimated low-visibility ticks. Adding five predictions raised the 90th percentile over available estimates from 72 to 85 mm. The main accuracy benefit came **after reacquisition**. All 22 low-visibility ticks on TT1345 remained unestimated. The clock change cannot recover a flight that lacks initial evidence.

Across 2,768 control ticks the single-core readout took 646 µs at the 95th percentile for TT1371 and 649 µs for TT1416. This one pass excludes rendering, detection, fallback and motor time. [Summary](summary.json) and [per-tick evidence](incoming.json.gz) include the elapsed times since fit via the last fit tick, history lengths, estimates and evaluator states.

## Cost during play

[TT1418](../tt1418_bridged_play/protocol.json) changed only the readout on the same corrected 134° wrist, TT1348 posture, fixed TT1110 calibration and TT937 initial memory. The arm received wrist RGB at 30 Hz, encoders and control at 60 Hz, and public scores. A plus means still playing at the two-return limit. The other starts ended in an arm fault.

| Assignment | TT1371 | TT1416 | First changed command tick |
|---|---:|---:|---:|
| 4830 | 0 | 0 | None |
| 13355 | 2+ | 2+ | 189 |
| 6910 | 2+ | 0 | 81 |
| 13260 | 0 | 0 | 72 |

On 6910 the first changed command coincided with an added extrapolation 83 mm off target. On the original motion the next two predictions were 88 and 93 mm off. This is a plausible cost of acting during occlusion. Command divergence prevents assigning the entire loss to one reading.

[TT1419](../../scripts/experimental/tt1419_bridge_audit.py) checked hardware, memory, command bounds, legal awards and identical first ball flights. The [live comparison](../tt1418_bridged_play/summary.json) shows better 90th percentile position error on 63 common first-delivery ticks, 90.4 → 65.9 mm. Both players still missed 13260. The previous player completed two games and hit the cap twice. TT1416 completed three and hit the cap once. These four starts give no evidence for a playing advantage.

Run the historical and event checks from the repository root.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
taskset -c 3 .venv/bin/python -m pytest -q tests/test_tt1416_occluded_arc.py
```
