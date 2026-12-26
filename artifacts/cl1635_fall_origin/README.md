# CL1635 · When can the cameras tell a nudge from a shifted ball?

[Protocol](PROTOCOL.md) · [Passive observer](../../scripts/continual/fall_origin.py) · [Acquisition](../../scripts/continual/fall_origin_images.py) · [Scoring](../../scripts/continual/fall_origin_score.py) · [Results](results.json) · [Tests](../../tests/test_fall_origin.py)

**A camera difference appeared early against the ordinary nudge. Matching the substitute's initial speed left less than one 30 Hz control interval in seven of eight rooms, even at the first differing pixel.** The wrist measurement removed four false indications at the cost of two timely ones. Reject this check for operation. All comparisons use synthetic public observations. No actual arm, motor command or deployment was involved.

## What changed in the images?

[CL1633](../cl1633_support_regression/README.md) had seven errors on 30 mm replacements and one on a nearby overlay. The [CL816 generator](../../scripts/continual/release_identity_images.py) renders the shifted case as a single visible ball. It descends under gravity plus a 30 mm shift accumulated uniformly over 64 ms. Then the shift remains constant. The ball does not visibly change color or shape at the switch. The velocity change is the available clue. A genuine nudge at 0.030 / 0.064 = 0.46875 m/s exactly matches this motion until the change.

Rerender all 88 [CL1626](../cl1626_pause_match/README.md) cases and add eight such genuine fast nudges. Preserve both cameras, the moving view on the last four rooms, the independent public Ready and research checks and [CL1632](../cl1632_earlier_reference/README.md) hand comparison. Verify original marks, prefix digests, Ready and research histories, appearance comparisons and bilateral timing against their archives. Compare hashes of every delivered decoded image and the actual tracked centers for each matched pair. One case per room per kind. Nominal arrival is the crossing of the assumed plane, with a shorter deadline for faster releases. All times charge the consuming read.

| Genuine motion vs shifted substitute | First differing image in either stream | Median time left | ≥33⅓ ms | ≥50 ms |
|---|---|---:|---:|---:|
| Drop | 66.7 ms in all eight | 127.8 ms | 8 | 8 |
| 0.15 m/s nudge | 66.7 ms in all eight | 113.1 ms | 8 | 8 |
| Speed-matched nudge | 100 ms once, 133.3 ms seven times | 19.1 ms | 1 | 1 |

The earliest differing center occurred on the same read as the first differing image in each pair. Against the fast nudge the side camera first differed at 133.3 ms five times and 166.7 ms three times. The wrist saw every first difference. These are optimistic bounds on distinguishability. A different pixel need not be identifiable as a switch. The ordinary nudge and drop have a lower initial speed, so early evidence there includes a speed confound.

## A measurement without the release clock

Each camera independently takes the median of five apparently stationary centers and radii. For two descending observations with chord duration h, average drop d and downward speed v, estimate the fall's zero-speed displacement as d − 9.81 h² / 8 − v² / (2 × 9.81). Use 20 mm per paused radius in each view. This local scale ignores perspective and camera motion. The gravity model predicts zero for a drop, a negative value for a nudge and +30 mm after the simulated change. Use the registered +15 mm midpoint throughout. A missing estimate abstains. The midpoint assumes this particular size of shift.

Only image times and measured marks enter the estimator. Tests change the clock origin and truncate every recording. The separate three-position side fit keeps gravity fixed. Requiring another observation can straddle the shift or leave no comparison at all. The two-view mean requires both estimates.

| At the original bilateral read, 96 offers | Timely | Late | False | Silent | Missing among 33 indications | ≥33⅓ ms | ≥50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1633 | 23 | 2 | 8 | 63 | 0 | 11 | 2 |
| Side | 22 | 2 | 7 | 65 | 2 | 11 | 2 |
| Wrist | 21 | 2 | 4 | 69 | 3 | 9 | 2 |
| Mean | 20 | 2 | 6 | 68 | 5 | 9 | 2 |
| Three side positions | 5 | 0 | 0 | 91 | 28 | 2 | 0 |

The three-position fit's zero false signals came entirely from missing evidence on those cases. On the 88 archived offers, the wrist estimate retained 16 of 17 timely indications and removed four of eight false ones. It lost the original nudge in 162600 and the new fast nudge in 162607. All four remaining errors were shifted substitutes in 162600–162603. Waiting another read before evaluating the wrist left one false signal in 162604, 11 timely and 14 late. Median lead fell to 8.1 ms, with zero full intervals remaining. Delay alone left all eight errors.

### Matched times before arrival

The next table asks whether each estimate orders the substitute above its matched release, then whether the fixed midpoint actually separates them. At each margin take the last qualifying read of the genuine example and use the same read in its matched substitute. Deadlines only select evaluation slices after inference. Each entry gives **ordered / separated / missing** among eight pairs. An identical measurement is neither ordered nor separated.

| Time remaining | Wrist vs drop | Wrist vs 0.15 m/s | Wrist vs matched speed | Side vs matched speed |
|---|---|---|---|---|
| ≥50 ms | 2 / 2 / 4 | 1 / 1 / 5 | 0 / 0 / 7 | 0 / 0 / 8 |
| ≥33⅓ ms | 4 / 4 / 3 | 2 / 2 / 3 | 0 / 0 / 7 | 0 / 0 / 7 |
| Last timely | 7 / 6 / 0 | 7 / 7 / 1 | 7 / 2 / 0 | 3 / 0 / 2 |

The substitute had greater raw side displacement than the original nudge in all eight pairs at the last timely read. That direction held in only two speed-matched pairs, with three ties. The wrist intercept ordered seven of eight on both comparisons. A good ranking very late does not establish a usable separation earlier. The reported [snapshots](results.json) also cover Ready, each bilateral indication, the next read, the two-view mean and the three-point fit.

As an exact identity control, assign a negative label to copies of every ordinary and original nudged release, keeping both full histories unchanged. Those 16 copies have identical cues by construction. The original bilateral signal fired on 13 copies and the wrist version on 12. These controls express a fundamental limit on any image-only decision. They are excluded from the 96 offers.

## Following the two independent checks

[Follow-up protocol](LATENCY.md) · [Simulation and checks](../../scripts/continual/fall_origin_latency.py) · [Results](latency.json)

Use the [CL1630](../cl1630_reacquire_drop/README.md) joint read only if both signals occur within 80 ms with no intervening stationary lock. The original comparison evaluated the added measurement at the bilateral read and kept its answer until both independent checks agreed. The follow-up evaluates it once at the first actual joint read. No extra waiting or retries. The wrist had a usable measurement at all 18 such reads.

| At joint read on 96 offers | Timely | Late | False | Silent | ≥33⅓ ms |
|---|---:|---:|---:|---:|---:|
| Existing checks | 8 | 5 | 5 | 78 | 2 |
| Wrist evaluated earlier | 7 | 5 | 3 | 81 | 2 |
| Wrist evaluated at joint read | 8 | 5 | 1 | 82 | 2 |
| Side evaluated at joint read | 8 | 5 | 5 | 78 | 2 |
| Mean evaluated at joint read | 8 | 5 | 4 | 79 | 2 |

The joint wrist comparison retained the eight timely indications and removed four errors, including the near overlay. The shifted ball in 162600 still passed. No timely joint indication had 50 ms left.

In 162600, the first visible difference and both joint cues occurred at 133.3 ms. The wrist image stamped 100.45 ms averaged eleven exposures from 46.36 to 74.54 ms, only four after the 64 ms velocity change. At that read the two centers differed by 0.062 pixels on the wrist and 0.145 pixels on the side camera. The inferred wrist offsets were −5.70 mm for the fast nudge and −5.67 mm for the substitute. Only 11.7 ms remained before arrival. These exposure times describe the failure after scoring. They never entered the estimator.

### Removing transport delay in simulation

Rerender only the original and fast nudges plus the shifted replacement in all eight rooms. Shift each exposure forward within the time available, keeping its duration and all receipt stamps fixed. Reduce simulated midpoint age from 40 to 15.5 ms on the shorter exposures and 60 to 23 ms on the longer ones. This assumes **zero transport time** from shutter close. It is an optimistic diagnostic. Both cameras still require their original processing and consuming reads. Check each held start, receipt schedule and deadline against the original.

The first different image against the speed-matched nudge now arrived at 100 ms in every room. Median time left rose from 19.1 to 52.5 ms. All eight offered one full interval, up from one. Four offered 50 ms, up from one. The original nudge already had at least 50 ms in every room.

| Joint read on matched 24 | Timely | Late | False | Silent | ≥33⅓ ms | ≥50 ms |
|---|---:|---:|---:|---:|---:|---:|
| Original delay | 4 | 3 | 4 | 13 | 0 | 0 |
| Original delay with current wrist evidence | 4 | 3 | 1 | 16 | 0 | 0 |
| Zero transport | 7 | 0 | 4 | 13 | 5 | 1 |
| Zero transport with current wrist evidence | 6 | 0 | 2 | 16 | 4 | 1 |

Shorter delay gained timely joint cues on fast nudges in 162601, 162603 and 162604. The fixed wrist rule retained those gains and lost the genuine fast nudge in 162600. Both 162603 and 162604 still passed on the substitute. More response time does not by itself solve the identity problem. These are inspected development cases and the motion model is synthetic. No joint signal authorizes movement here.

## Reproduction

Use the [CL1616](../cl1616_ready_gate/README.md) environment with the public pinned Ready observation modules and OpenCV 4.12.0. From the repository root, keep BLAS and OpenMP to one thread. To regenerate, start with generated outputs absent in a separate copy, retaining both protocol files and all earlier studies. Run the following in order.

```sh
python -B -m scripts.continual.fall_origin_images
python -B -m scripts.continual.fall_origin_score
python -B -m scripts.continual.fall_origin_latency
```

To verify the stored files, run the following without removing outputs. The latency command recomputes its comparisons from the archived frames' digests and marks when the archive exists. Each compressed block pins its source inputs. CPU times are machine-specific.

```sh
sha256sum -c artifacts/cl1635_fall_origin/SHA256SUMS
python -B -m pytest -p no:cacheprovider -q tests/test_fall_origin.py
python -B -m scripts.continual.fall_origin_latency
```

Recorded serial CPU was 207.51 s for the primary rendering, 0.49 s for scoring and 53.99 s through the follow-up rendering, about 262 s before verification and analysis.
