# CL712 · Motion during and after a stroke

**Keep continuity and settling alongside successful play.** A single score for fewer movements would reward giving up. In the two CL709 panels the aligned holds earned 20 flights but **zero** active opening pairs. Their targets never passed the movement threshold. Seven of eight reset releases earned active pairs. Even on those seven, a joint reversed direction during 85 of 203 observed target holds. In CL710, repeated reversals during holds were common across the five simulated joints. The real Desk 65 pitch readings show one clear candidate for repeated movement after a stop, on the shoulder.

## Motion during successful play

Use the original reset learner in [CL709](../cl709_native_labels/PROTOCOL.md) and the unmodified table prior in [CL710](../cl710_return_labels/PROTOCOL.md) as references. Include whole drops with two or more credited opening contacts in succession at upward face speed over 0.05 m/s, and whole table points with at least one counted return. Baseline earned 16 returns across eight starts with ten points. The two other points had no above-threshold arm movement. Desk 65 includes every Reactive 8 activation, with no comparable outcome label.

| Record | Signal | Moving / observed s | ≥2 axes while moving | Starts / stops | Axis reversals | Speed °/s | Jerk °/s³ | Jerk/speed s⁻² |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CL692, 4/4 | target | 3.08 / 11.15 | 97% | 185 / 183 | 151 | 27.9 | 183808 | 6743 |
| | actual | 6.60 / 11.15 | 86% | 67 / 65 | 234 | 16.3 | 105507 | 6417 |
| CL694, 3/4 | target | 2.72 / 8.78 | 94% | 163 / 160 | 140 | 24.6 | 164940 | 6716 |
| | actual | 5.48 / 8.78 | 84% | 46 / 43 | 181 | 15.6 | 109550 | 6625 |
| CL710, 8/10 | target | 18.83 / 43.82 | 91% | 36 / 33 | 273 | 252.9 | 438217 | 1773 |
| | actual | 24.97 / 43.82 | 87% | 39 / 34 | 614 | 193.7 | 195771 | 1035 |
| Desk 65, 8 | target | 3.17 / 6.56 | 81% | 18 / 25 | 60 | 16.2 | 15810 | 954 |
| | encoder | 3.67 / 6.56 | 49% | 25 / 23 | 34 | 17.4 | 16254 | 1031 |

The joint breakdown matters. CL694's successful reset drops had 0, 50, 43, 44 and 44 measured reversals across pan, shoulder lift, elbow, wrist flex and roll. Pan never exceeded 3°/s. Roll moved for only 1.60 s compared with 4.67 s at the shoulder. CL710 had 106, 134, 142, 130 and 102 respectively. Concurrency measures overlap, without establishing the right phase or speed relationships.

## What happens while the target is flat?

Each joint is scored separately from the first observed sample at its new target to the last equal target before any change or end. Require an observed change and at least 100 ms of follow-up. Other joints can still be driving the arm. Path sums all observed absolute differences, including subthreshold motion. Excess is path minus absolute net displacement within each hold. Late path includes only intervals starting at least 100 ms into the hold.

| Same trials as above | Holds | ≥1 reversal | ≥2 reversals | Path ° | Excess ° | Late path ° (eligible holds) |
|---|---:|---:|---:|---:|---:|---:|
| CL692 | 120 | 56 | 19 | 35.63 | 22.24 | 2.94 (119) |
| CL694 | 83 | 29 | 8 | 22.68 | 14.02 | 1.65 (83) |
| CL710 | 105 | 100 | 98 | 1597.04 | 340.88 | 440.38 (105) |
| Desk 65 | 24 | 2 | 1 | 11.69 | 5.80 | 3.61 (22) |

On Desk 65, attempt 51 had one shoulder reversal. In 56 the shoulder traveled 1.22° over a 400 ms hold starting at +566 ms, returned to the initial reading, and reversed twice. Of that travel 0.88° came after 100 ms. These small samples cannot separate actuator delay, joint coupling, impacts, encoder noise or mechanical oscillation. The traces cannot measure paddle or camera flex. Totals vary with exposure and stroke size. Holds on the same arm are dependent.

## Measurement limits and reuse

- Native samples use simulated time at 60 Hz. CL709 accumulates the issued rates from the initial pose with the audited full-scale stride and checks every target against the 4096-count grid. CL710 uses the logged clipped references. Both compare pre-action target and joint position at each tick. The last action has no matching next position. Actual positions are simulated joint samples, independent of the controller's delayed measurements. Policy runtime is a different clock.
- Alternating command holds strongly affect the estimates. Taking every other sample from zero reduces CL694 target starts from 163 to 36 and median target jerk/speed from 6716 to 692 s⁻². Actual starts fall from 46 to 30 and actual jerk/speed from 6625 to 909 s⁻². Decimation can hide reversals. Avoid comparing roughness across clocks or treating reduced sample rate as a motor improvement.
- [Public Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) supplies only three pitch axes on irregular read times. Targets are indexed by the selecting read. Acknowledgement happens later. No interval precedes the first sample, so an immediate initial command is absent from derivative estimates. Read quantization and rounding strongly affect jerk and reversal counts.
- Movement requires absolute speed above 3°/s on any included axis. Starts and stops are observed transitions only. Reversals count sign changes across successive moving intervals on each axis, including across pauses. Derivatives use adjacent differences divided by time and recursive midpoint timestamps. Each RMS uses elapsed-time weights and Euclidean norms on intervals spanning any movement. Speed, acceleration, jerk and jerk/speed are separate medians over eligible trials. Inactive values remain blank. Other columns pool durations and counts.
- For future comparisons, keep a fixed clock, retain matched failures and require active performance to survive alongside reduced actual reversals, settling travel and speed-adjusted jerk. Check every axis. Useful stroke reversals are expected. These records offer no safety or deployment threshold.

Run `.venv/bin/python -m scripts.continual.motion_quality` from the repository root with the pinned public Git object available. Run `.venv/bin/python -m pytest -q tests/test_motion_quality.py` for synthetic checks. [Protocol](PROTOCOL.md) · [Every role, axis and outcome subset](summary.csv) · [104 trajectories with individual hold measurements](trials.json.gz). The scorer has no simulator dependency.
