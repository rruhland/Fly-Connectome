# CL1473 · Delaying a table stroke and limiting its speed are different tests

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/desk_bandwidth.py) · [Results and source hashes](results.json) · [Tests](../../tests/test_desk_bandwidth.py) · [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65)

**Start with separate camera and command delays at native speed.** All 44 legal strokes in the six archived [CL909](../cl909_intercept_games/README.md) games corresponding to the pilot fit a three-quarter reference rate up to the last complete precontact tick. Only one fits half rate. A 30 Hz position hold with the native per-write limit would halve the available speed. The real arm evidence supports timing, small pitch changes and movement during holds. It does not identify a large-stroke table actuator.

## What the arm actually did

Desk 65 Reactive 8 activations 51–58 contain 205 completed reads and 161 writes. In ms, median / p95 pooled within each stage.

| Clock | Observations | Median | p95 |
|---|---:|---:|---:|
| Consecutive active reads | 197 | 33.32 | 33.99 |
| Status request to sample | 205 | 10.94 | 11.47 |
| Sample to verified write, summed within exchange | 161 | 7.68 | 8.28 |
| Latest side image stamp to consuming read | 196 | 15.91 | 34.65 |

Nine reads had no new side frame, eight had two and 172 included at least one reconstructed point. The latest frame can lack a usable ball. These timestamps do not identify exposure time. Failed terminal exchanges are missing. Keep acquisition, control, verification and resulting movement on separate clocks.

Measure from selection of the first goal at least .25° from the reference origin to the first of two consecutive samples with ≥.25° travel in that direction from the selection reading. Stop on a gap over 55 ms or lost goal sign. The rounded public data reproduce all reported responses within 1 ms, including missing outcomes. R8 shoulder took median 200 ms (7/8), elbow 67 (8/8), flex 133 (8/8). All eight showed zero pitch change at the first following read. At about 100 ms the median changes were +.09°, −1.10° and −.18°, despite all three references being negative. The earlier ten R7 activations took 200 (7/10), 100 (10/10) and 100 ms (7/10). **These are times to measurable travel.** They include the applied sequence, loading, sampling and movement. Adding them as pure transport delays to an existing motor would double-count response time.

## Speed and distance

Read [CL1426](../cl1426_pitch_interruption/README.md) uninterrupted carry and the first eight [CL651](../cl651_fresh_motion/README.md) carry/live-3 games used for the donor. The CL909 extension matches the pilot roster using archived games only. Count side 1 contact followed by a legal return. Serves add zero. All games end with an arm fault. No crossing a new feed. Each table column below uses the legal requests only, except the opening and failure counts.

| Archived motion | CL1426 | CL651 | CL909 |
|---|---:|---:|---:|
| Paid requests / all | 29/37 | 14/22 | 44/50 |
| Paid opening requests | 8/8 | 7/8 | 6/6 |
| Contacts on failed requests | 4/8 | 6/8 | 2/6 |
| Median request to contact, ms | 469 | 461 | 455 |
| Median contact to recovery cue, ms | 131 | 132 | 132 |
| Median flex change at +100 ms, degrees | −11.87 | −11.79 | −8.86 |
| Two-tick blocks exceeding an R8 pitch encoder peak | 381/401 | 171/187 | 615/622 |
| Two-tick blocks exceeding an R8 pitch reference peak | 362/401 | 156/187 | 601/622 |

For each joint, take absolute change over nominal 33 ms divided by actual elapsed time. Use all sliding windows for peaks, then the median peak across table requests or the maximum across complete R8 activations. Table values are in degrees/s, requested reference / observed encoder.

| Joint | CL1426 | CL651 | CL909 | R8 maximum |
|---|---:|---:|---:|---:|
| Pan | 125 / 138 | 115 / 133 | 150 / 145 | unavailable |
| Shoulder | 81 / 64 | 85 / 63 | 42 / 45 | 21 / 19 |
| Elbow | 66 / 67 | 67 / 69 | 35 / 36 | 46 / 29 |
| Wrist flex | 184 / 169 | 164 / 164 | 144 / 123 | 38 / 19 |
| Roll | 161 / 154 | 110 / 118 | 85 / 86 | unavailable |

R8 maximum absolute excursion from the initial reading was 1.58°, 3.34°, 2.37° for shoulder, elbow and flex. R7 reached 1.41°, 3.43°, 3.78°. **Every legal stroke on each panel exceeded the full R8 flex excursion by +100 ms.** The CL909 elbow moved positive by over .04° on 28/44 at +100 ms and negative on zero. All eight R8 elbows moved negative. Do not infer transfer from similar elbow peak averages alone. At CL909 contact the median absolute displacement was 43.53°, 4.69°, 3.14°, 24.31°, 34.32° in table order. The final 33 ms alone contributed 4.86°, 1.66°, 1.19°, 2.29°, 1.26° in absolute changes. Losing these movements can matter even when a joint has ample total time to reach its endpoint.

## Suggested simulation curriculum

1. Keep the native 60 Hz baseline. Queue only issued increments for one and two ticks (16.7 and 33.3 ms) and test the same extra camera delays independently, then together. A two-tick command queue is a stress larger than the measured sample-to-ack time. Four ticks is a further stress. Preserve current encoders, actual applied references, pending changes and their ages. Keep observation timestamps distinct from receipt. Include every early miss.
2. Separate 30 Hz decisions from position holds. Repeat a chosen bounded velocity increment on both 60 Hz steps to preserve throughput while reducing decisions. Log actual clipping on each step. This cannot reproduce every midpoint. Even with the two endpoints given in hindsight, linear half-steps miss the CL909 flex reference midpoint by up to .72°. A single increment followed by zero is a separate bandwidth test.
3. At 60 Hz, compare the native .8 normalized increment limit with .6, then .4. Test recovery and approach limits separately. Treat 100°/s as an illustrative stress based on a documented setting. No device change or claim of measured maximum speed.

| Per-axis budget | CL909 over budget, native steps | CL909 over budget, 33 ms blocks | CL909 historical poses fitting after 33 ms dead time | CL1426 | CL651 |
|---|---:|---:|---:|---:|---:|
| ¾ native, 178.76°/s | 0/1,259 | 0/622 | 44/44 | 29/29 | 14/14 |
| ½ native, 119.18°/s | 832/1,259 | 408/622 | 15/44 | 17/29 | 10/14 |
| 100°/s | 894/1,259 | 451/622 | 12/44 | 12/29 | 9/14 |

The .6 limit is a useful low-disruption control on archived CL909 approaches. It already excludes 171/818 native steps on CL1426 and 46/385 on CL651. Reference increments are differences of successive pre-action targets in degrees. The native cap is .8 × 5.2 / 60 radians per tick. Desk targets enter the following read. Count nonoverlapping complete two-tick blocks from each request, including exact contact ticks. Unpaid misses run to the last recorded read and remain separate.

For the pose test, linearly interpolate the contact position between adjacent encoder samples. Require every absolute joint displacement from request to fit the stated speed times remaining time. This idealization ignores acceleration, velocity at impact, preexisting motion and coupling. It says nothing about the result of another stroke. The 100°/s CL909 counts at 0, 1, 2 and 4 extra ticks are 12, 12, 12 and 10. Using just the three pitch axes gives 28, 28, 28 and 27. At two ticks, using the bracketing positions instead gives 12 or 11 on all axes.

## Recovery and residual movement

In the same feed, CL909 allows median 1,125 ms from recovery to the next cue, minimum 750. At 100°/s the next measured pose fits 39/44 times with zero extra delay and 36/44 with two ticks. The recorded joints stayed within 1° of the original reference for median 608 ms before the next cue, minimum 67. A slower recovery is worth testing independently. Monitor lost readiness on the shortest intervals.

After the first read reflecting a changed target, require three more nominal 33 ms intervals without another change on that axis, checking intervening 60 Hz references too. Median observed paths in this window were 6.26°, 3.88°, 10.51° on CL909 pitch and .18°, .17°, .18° on R8. Nine of 29 R8 axis windows accumulated at least .25°. Four went at least .08° outside their start-to-end interval. Other axes may still be active. The first read comes later on Desk, so the windows miss different amounts of early motion.

Separately, on the 72 R8 intervals with all three pitch targets held, 34 of 216 axis changes reached two counts. The six consecutive opposite changes of at least two counts on both sides all involved shoulder. Three occurred during holds, on 51 with a write and 52 and 56 without one. The maximum observed time after selection of the last write was 367 ms. No 500 ms settling test is supported. Preserve movement through the next observation and collision. A quiet reading cannot authorize a release or a stop.

## Reproduce

From the repository root with the public real-bouncing commit available locally.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.desk_bandwidth
.venv/bin/python -m pytest -q tests/test_desk_bandwidth.py
```

Eight tests passed. Final analysis used .81 Python CPU seconds excluding tests. All values describe archived development histories. Multiple requests share games and longer games contribute more. No reissued commands, interactive outcomes, learning comparison, new qualification or hardware validation.
