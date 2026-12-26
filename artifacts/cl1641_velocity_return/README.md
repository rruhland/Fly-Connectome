# CL1641 · A returned position can still precede a stop

[Protocol](PROTOCOL.md) · [Observer audit](../../scripts/continual/velocity_return.py) · [Panels and Desk comparison](../../scripts/continual/velocity_return_score.py) · [Results](results.json.gz) · [Tests](../../tests/test_velocity_return.py)

**All 12 naturally occurring paired positions predicted a usable velocity on the next read. Eleven came from one setup and there were no side-only detections for comparison.** After masking a single preceding ball center on fixed histories, 44 of 1,217 paired positions preceded another optical gap. Sixteen of those failures coincided with recorded pitch changes above four counts. Keep the [CL1640](../cl1640_paired_position/PROTOCOL.md) cue diagnostic. These observations cannot establish reliable braking or an improvement in play.

## Recorded histories independent of the motivating cases

Exclude all CL1613, CL1546, CL1570 and CL1640 trajectories. The eight earlier development panels comprise 188 simulated releases and 32 held controls. Of those, 183 releases activated and no holds did. The paired panels reuse launches across clocks or surfaces. They cover 116 distinct release seeds. Count effects per trajectory and per eligible read. The 4,532 active choices span different players and camera schedules.

At each active choice, use the latest valid side velocity stamp in the received history. The [CL1613](../cl1613_camera_brake/README.md) precursor to expiry is age above 86⅔ ms and at most 120 ms. A paired position requires a ball and paddle face on the last side frame delivered on this read plus a wrist ball. Both stamps must be at most 68 ms old, within 52 ms of each other. A syntax check verifies the same CL1640 Python predicate without importing its renderer. Rebuild sample availability with [the optical observer](../../scripts/continual/flexible_desk.py) and check every result and delivery time. Freeze the cue before looking at the next exchange.

Among 195 natural precursors there were 12 pairs, eight empty side batches and 175 without a usable side ball and face. All 183 non-pairs were followed by an optical stop. Among the 65 precursors with a recorded pitch increment above four counts, those same 12 pairs recovered and 53 non-pairs stopped. Two pairs occurred on first offers and ten later. The paired cases involved nine distinct launch seeds, all at trace indices 23 or 24. In every case the previous side frame lacked a ball, the current pair restored the position and the next read supplied velocity. Setup index 1 accounted for eleven and index 3 for one. The side ball and face alone produced the same natural predictions. There is no independent evidence here for a wrist benefit in those 195 reads.

## Single missing detection on a fixed trajectory

For each eligible example, hide the preceding read's side ball after play has already started. Require a single original side velocity on that read and the current one. Recompute the optical observer through the missing center, the observed current center and the next read. The current read now lacks a velocity. Require the older timestamp to be valid but near expiry and verify the next-read availability against the original. Expiry would follow a further empty read in every such example. Preserve the original images' detected marks and commands everywhere else.

| Earlier panel | Active / releases | Natural pairs recovered / pairs | After masking, failures / pairs | Failures / pairs with >4 counts |
|---|---:|---:|---:|---:|
| [CL1410 varied spin](../cl1410_free_drop/README.md) | 31 / 32 | 3 / 3 | 12 / 169 | 7 / 105 |
| [CL1442 original](../cl1442_renew_motion/README.md) | 32 / 32 | 2 / 2 | 6 / 178 | 2 / 105 |
| CL1442 livelier | 32 / 32 | 2 / 2 | 8 / 246 | 3 / 162 |
| [CL1508 inward](../cl1508_release_learning/README.md) | 12 / 12 | 0 / 0 | 4 / 63 | 1 / 31 |
| [CL1530 even exposures](../cl1530_stopping_play/README.md) | 16 / 16 | 3 / 3 | 5 / 130 | 0 / 65 |
| CL1530 stamp-locked | 16 / 16 | 2 / 2 | 3 / 133 | 1 / 71 |
| [CL1555 constant law](../cl1555_flight_switch/README.md) | 22 / 24 | 0 / 0 | 2 / 140 | 1 / 86 |
| CL1555 combined law | 22 / 24 | 0 / 0 | 4 / 158 | 1 / 82 |
| All trajectories | 183 / 188 | 12 / 12 | 44 / 1,217 | 16 / 707 |

The paired cue recovered 1,173 times and failed 44 times (3.6%) in 42 of 164 histories containing such examples. Ten had no side delivery and 34 had no detected side ball. For the 707 with large original increments, seven empty batches and nine missing balls produced 16 failures in 15 histories. First offers had 2/184 failures and later offers 42/1,033. The unpaired side-only subgroup had 69/517 failures (13.3%). Requiring the wrist excluded those failures and 448 successful recoveries. The distributions differ. Pair availability can itself depend on flight phase or direction.

**A failure in the same timing window.** In [CL1410 seed 139104](../cl1410_free_drop/vision/local/part-0.json.gz), the side batch was empty at 233.3 ms. Hide the center at 266.7 ms. At 300 ms, trace index 24, both cameras have centers and the latest velocity is 108.9 ms old. The following read has no side delivery, taking that age to 142.2 ms. The unchanged player had issued an eight-count pitch increment at 300 ms. Among 153 interrupted pairs at indices 23–24 this is the one failure. This timing slice is descriptive after inspecting the natural cases.

Positions within a trajectory overlap. The interruption is an observation edit at the detector output. There is no new tracking, controller, actuation or ball response. A large increment is the maximum absolute change across the three recorded pitch targets, in units of 360/4096 degrees. The action that a changed player would have chosen is unknown. This audit cannot count causal abrupt stops, assess dropout prevalence or establish a safe exception to the cap.

## Published Desk 65 diagnostic

Use [public Reactive 8 records](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) for activations 51–58, grouped by all 205 completed read times. The extract omits wrist timestamps and a direct velocity channel. Use a **position proxy** only. The latest delivered side receipt must be at most 68 ms old with a ball radius, face and wrist mark. Score whether the next completed exchange has any reconstructed optical point. Missing final follow-up stays censored.

| Current apparent pair | Next point | Frames but no point | No delivery | Censored |
|---|---:|---:|---:|---:|
| All | 125 | 4 | 6 | 5 |
| Observer retained no timestamp | 33 | 4 | 2 | 4 |
| Previous read had no point | 7 | 2 | 0 | 4 |

The rows overlap. Of the last row's nine observable follow-ups, all seven successes already had a reconstructed point on the current read. The two misses in activations 51 and 52 had raw marks but no reconstructed point on either read. The retained timestamp describes observer state. Simulated velocity age is unavailable here. These eight earlier activations cannot validate the two-camera time window, velocity recovery or arm commands under CL1640.

## Verify

From the repository root, with the historical Git object available, run the following in the project Python environment.

```sh
sha256sum -c artifacts/cl1641_velocity_return/SHA256SUMS
python -B -m scripts.continual.velocity_return_score
python -B -m pytest -p no:cacheprovider -q tests/test_velocity_return.py
```

The scorer recomputes and compares the stored results when present. Recorded scoring cost 1.38 CPU seconds. Seven tests cover camera chronology, clock shifts, prefix censoring, a natural recovery, an interrupted failure, Desk batching and reconstruction of every simulation. No hardware, private files, new controller decisions, parameter search or deployment.
