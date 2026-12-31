# CL1981 · Estimating the rebound at a different speed

**The new motor made more openings, with no increase in fitted-arm triples over CL1968.** On 420 simulated releases with actuator responses based on earlier Desk fits, there were 340 powered openings vs 330, 116 pairs vs 109, and 48 triples for both. Three triples gained in three separate histories and three lost. The [main criterion](COMPARE.md) failed. On the weak fitted ball alone it reached 41 openings vs 32 for CL1968, 34 for fixed Desk and 30 after reset. No pair on that weak ball.

The fitted relationship between incoming speed and the visible rebound helped on contacts with speed-dependent damping. Its effect on runs was small and missing on some slower arms. Keep it as a measurement and adaptation result for further study. A separate [false-turn check](EVIDENCE.md) identified a risk with stationary ball marks. The locked estimate is unsuitable for physical use.

[Protocol](PROTOCOL.md) · [Parameters](curve-198103.npz) · [Public update](../../scripts/continual/speed_curve_memory.py) · [Scored histories](steady.json.gz) · [Analysis](report.json) · [Motion](motion.json)

## Results from rest

Each release starts at a simulated Ready with no preparation or automatic positioning. The [paired camera proxy](../../scripts/continual/speed_curve_experiment.py) uses the CL1958 camera, direct proposals, receipts and expiry plus CL1965 optical observation. These are unsealed development tests. All 600 fresh steady releases registered a blade. Of 576 activations, two were late. All activated records caused an update, 575 had at least one inferred turn and 568 had two. A prior measurement was available on 496 of 600 releases. Median activation lead 60 ms.

A powered return needs upward local blade speed above 50 mm/s and a peak at least 45 mm above separation before expiry. Count consecutive qualifying returns starting at physical contact two. The first contact alone scores zero. The last column regrades the same motion at 50 mm. Every wait stays in the denominator. Primary median one, longest six, no eights, no powered initial impacts.

| Feedback on 600 offers | Openings | Pairs | Triples | Fours | Returns | 50 mm |
|---|---:|---:|---:|---:|---:|---:|
| CL1981 curve | 496 | 222 | 125 | 66 | 943 | 885 |
| CL1968 | 487 | 215 | 121 | 62 | 916 | 866 |
| CL1968 timing-only fit | 486 | 209 | 109 | 42 | 858 | 799 |
| Reset to broad | 462 | 198 | 98 | 37 | 807 | 734 |
| Fixed Desk | 440 | 146 | 11 | 1 | 598 | 541 |
| Fixed quick | 353 | 163 | 76 | 29 | 634 | 566 |
| Matched unconditional fit | 458 | 176 | 95 | 39 | 782 | 713 |
| Initialization before coefficient training | 486 | 220 | 115 | 61 | 913 | 866 |
| Speed independent, separate training | 497 | 228 | 117 | 60 | 932 | 873 |
| Speed independent, suppress slope | 491 | 227 | 122 | 62 | 934 | 879 |
| Invert slope | 494 | 229 | 116 | 60 | 940 | 886 |
| No confidence attenuation | 498 | 222 | 124 | 66 | 945 | 882 |
| Keep only first update | 494 | 218 | 119 | 67 | 934 | 878 |
| Keep only latest update | 491 | 221 | 121 | 68 | 934 | 883 |
| Reverse all estimates | 426 | 111 | 32 | 12 | 583 | 521 |
| Rotate usable feedback across setups | 469 | 151 | 51 | 21 | 697 | 640 |

Relative to CL1968, the curve gained 17 openings and displaced eight, gained 13 pairs and displaced six, gained 12 triples and displaced eight. The difference in total returns was +27, with a descriptive 95% interval of −9 to +67 from 10,000 paired resamples of entire histories. Against the strongest fixed motor overall, broad, +136 (+86 to +187). Broad and both adaptive motors first gave 135 returns over the 100 initial offers. By attempt the new rule yielded 135, 157, 168, 155, 172, 156 vs 135, 148, 161, 150, 169, 153 with CL1968. Keeping several updates has little demonstrated advantage over first only or latest only.

## Where the speed relationship helped

![Prediction errors and transfer by arm response and material](estimates.svg)

These families each have ten simulated configurations and six releases per configuration. Three changed rigs in every ten. The first seven use variants of prior fitted joint responses, including assumptions for unmeasured directions. In the figure the scorer evaluates the relationship inferred from earlier observations at the current actual approach speed, comparing three estimates on exactly the same physical contacts. The acting law has no access to that speed. A flat estimate is the weighted constant fit to the same prior data. The test of the opposite sign reverses the slope around its 1.9 m/s intercept.

**Fitted responses.** 405 activations on 420 offers. The main rule gave 536 returns and 20 fours vs 515 and 21 with CL1968. Its +21 return advantage had interval −3 to +48 and remained +13 after deleting the best history. At 50 mm, 498 returns and 46 triples vs 487 and 46. The strongest fixed comparator for these groups was the equal-exposure unconditional fit with 491 returns and 46 triples at 45 mm. Relative to that comparator, +45 returns (+21 to +71), 26 openings gained and two lost, eight triples gained and six lost.

**New combinations of extra delay with weak or nonlinear contact.** 88 returns in 120 releases vs 89 with CL1968, 96 from separately training without speed dependence and 98 fixed Desk. No triples. The ordinary weak fitted improvement vanished with extra delay. At 50 mm the nominal weak fitted group reached 30 openings, matching Desk and exceeding CL1968 by two.

**Speed-dependent contact.** Across moderate damping, stronger damping and delay with damping, the mean absolute ratio error at the next contact fell from .0375 with a flat estimate to .0196 with the fitted slope, vs .0830 after reversing the slope. That comparison covers 144 second contacts with previous evidence. On the weak constant group the same fitting instead raised the error from .0115 to .0180. Across all ten groups, .0180 to .0160.

On all 180 offers in the three speed-dependent families the curve gave 275 returns and 27 triples vs suppressing the slope 269 / 24, retraining without it 272 / 26 and reversing the slope 271 / 23. This narrowly met the separate mechanism criterion. The difference vs retraining was only one triple, five gained and four lost, and total returns fell behind after deleting the most favorable history. At 50 mm, 26 triples vs 24, 24 and 23. On the strong damping group alone, 11 pairs and two triples vs four and one with CL1968 and none from resetting. On moderate damping, 50 pairs and 25 triples vs 48 and 26 with CL1968. No general advantage from assuming speed dependence on every setup.

In a [post-comparison check](CROSSCHECK.md) using only the visible speed and ratio at the next inferred turn, mean absolute error on the 144 speed-dependent second turns was .0276 vs .0452 flat and .0904 after reversing slope. Across 469 second turns overall, .0263 vs .0317 and .0502. This can reflect common camera bias. It does not require hidden contact labels.

## Unannounced changes and missing feedback

Among 24 histories of four drops each on A, B and A again, there were 276 activations and one late observation out of 288. The [switch comparison](switch.json.gz) interleaves different actuator responses, elasticity changes and replacement of a constant law by a speed-dependent one or vice versa. For the last comparison the laws agree at 1.9 m/s approach and 16 mm radius. The observer receives no notice of a switch or restoration.

| Memory | Returns A / B / A | First offer of each stage | Total returns | Triples |
|---|---|---|---:|---:|
| CL1981 | 113 / 128 / 115 | 25 / 30 / 25 | 356 | 32 |
| CL1968 | 115 / 130 / 112 | 25 / 27 / 22 | 357 | 31 |
| Reset | 117 / 130 / 107 | 25 / 30 / 24 | 354 | 31 |
| Matched fixed | 115 / 140 / 117 | 25 / 29 / 25 | 372 | 38 |
| First observation | 121 / 131 / 125 | 25 / 30 / 29 | 377 | 31 |
| Latest observation | 119 / 137 / 117 | 25 / 26 / 28 | 373 | 33 |

The first estimate alone outperformed continued updates by total. At 50 mm, 319 returns with the curve vs 352 fixed. On the 12 sessions with different laws matched at one speed, 186 returns and 22 triples vs fixed 191 and 25. Error at contact two increased from .0288 flat to .0313 with the estimated slope. No evidence for reliable change handling or restoration.

In the [sparse check](sparse.json.gz), omit every third side observation only from the learning record on 180 reused offers. Of 177 activations, 132 yielded a turn and 69 yielded two. Body evidence still allowed updates. The tenth percentile of the applied update fraction among attempts with previous evidence was .78. The curve yielded 328 returns and 45 triples vs 335 and 48 without attenuation. On the fitted subset, 185 / 16 vs 190 / 17. This missed the confidence criterion. On ordinary steady data, the unattenuated model also reached 945 vs 943 returns.

On all [624 reused CL1968 offers](earlier.json.gz), reset, Desk and CL1968 commands, activations, measured motion, held travel, contacts and scores were reproduced exactly. CL1981 obtained 945 returns and 118 triples vs CL1968 957 and 119. On the 312 fitted offers, 432 / 38 vs 423 / 37, still behind reset's 44 triples. On the 78 weak fitted offers it reached 51 openings and three pairs vs 45 and zero with CL1968 and 49 and five with Desk. At 50 mm all three reached 33 openings.

## Rendered MJPG with hands

In [eight histories overlapping the steady panel](images.json.gz), all 48 registered a blade, 44 activated and none were late. Both inferred turns were visible on all 44 activations. Count all offers. The same proxy settings had 47 activations and 90 CL1981 returns vs 82 from the images. On just the 44 common activations those totals were 78 and 82. The three proxy-only activations contributed twelve returns.

| Feedback | Returns | Pairs | Triples | 50 mm returns | Returns / triples on the 42 fitted offers |
|---|---:|---:|---:|---:|---:|
| CL1981 | 82 | 17 | 14 | 79 | 74 / 12 |
| CL1968 | 86 | 18 | 14 | 85 | 75 / 12 |
| Reset | 73 | 16 | 13 | 71 | 66 / 12 |
| Desk | 58 | 16 | 5 | 56 | 54 / 5 |
| Speed independent, separate training | 74 | 17 | 10 | 73 | 65 / 8 |

On the fitted subset, CL1981 had 35 openings, one more than CL1968, and 14 pairs, one fewer. The rendered runs showed no overall gain over CL1968. They are simulated and share physics with the proxy test.

## Why the third powered return was missing

![Locations relative to the blade for paired releases missing the next contact](crossings.svg)

On fitted responses 116 releases reached two powered returns. Of those, 48 made a third powered return, 13 had insufficient upward speed at that contact, 13 had a short rise, and 42 had no further contact. A [separate mechanical check](LOSSES.md) found that **all 42 crossed outside the disk during active control**. Every one of 41 corresponding failures from CL1968 and 33 from reset did too. The conditioning selects different subsets of the same panel for each motor.

At the missed crossing, the larger component in all 42 new cases was along tangent Y. That component alone exceeded the 76 mm radius in 40 cases. The direction varied, 16 positive and 26 negative. Here X follows the normalized vector `(nz, 0, −nx)` for blade normal `n`, and Y is `n × X`. [Exact reissue](../../scripts/continual/speed_curve_loss.py) · [Locations](losses.json). Blade-relative Y is approximately horizontal in the side image. The acting motor uses vertical gap and speed. A useful next test is whether the recorded horizontal displacement and speed can help keep the next return over the disk.

The advantage on the weak fitted motor was limited to openings. Among the 41 openings, the next return was too short 26 times, too slow seven times and missing eight times. Of ten gained openings compared with CL1968, nine attained a higher absolute peak. Median gain in surface speed was 94 mm/s. The weak-ball limitation and the missing-contact pattern require separate checks.

## Whole-arm motion

The pitch references obey ±34 counts, ±8 per read, and ±4 change during activation at 30 Hz. Pan and roll remain at Ready. All five axes are included over 60 reads. The expiry command holds the last target, potentially near a travel limit. The new law reached a bound at the end of 523 of 600 offers. Continue simulation for 15 held reads to measure joint travel. The table gives issued / measured motion, then mean / maximum retained path in counts.

| Motor | RMS speed rad/s | RMS jerk rad/s³ | Jerk per speed s⁻² | Rapid turns/s | Held path |
|---|---|---|---|---|---|
| CL1981 | .244 / .181 | 160 / 93 | 632 / 479 | 7.27 / 6.79 | 6.93 / 40.69 |
| CL1968 | .254 / .186 | 174 / 98 | 663 / 500 | 8.23 / 7.44 | 9.09 / 40.69 |
| Reset | .253 / .180 | 174 / 99 | 665 / 524 | 8.72 / 7.49 | 9.76 / 43.38 |
| Equal-exposure constant | .249 / .176 | 171 / 97 | 662 / 527 | 8.65 / 7.28 | 7.53 / 39.77 |

At the same first 15 active reads and within 10% measured speed of CL1968, measured jerk per speed was 488 vs 488 on 477 offers. Matching each pitch separately gave shoulder 543 vs 538 (453 offers), elbow 480 vs 482 (381), wrist 470 vs 463 (439). The whole-window gains do not establish smoother motion at matched speed. After expiry or the horizon on active releases, the face center traveled 8.43 mm on average and 38.52 mm maximum vs CL1968 9.49 / 42.36 mm. Largest measured excursions outside the start–end interval increased at all three pitches, 4.84 / 4.93 / 2.84 counts vs 3.97 / 4.09 / 2.81. Positions sampled at 30 Hz can miss faster movements.

Compared with CL1968, 475 releases issued at least one different target. On 444 the target changed before contact two on the CL1968 clock and on 414 the rounded position already differed by that time. Median delay to the first differing reading was two reads.

## An unsupported visual turn

A post-lock regression test exposed a failure of the gravity fit. A stationary or steadily drifting ball mark and a face moving through its neighborhood can appear to form a rebound. A constant mark has zero measured velocity. Imposing gravity independently on the neighboring segments creates opposite center-time velocities. The [diagnostic](EVIDENCE.md) constructed 2304 such adversarial tracks. Every track produced at least one erroneous turn in the raw estimator. These tracks explicitly cross the expected contact neighborhood. They measure a failure mode and do not estimate its frequency during play.

A [separate check](../../scripts/continual/speed_curve_support.py) required a measured descent of 6 mm into the neighborhood and ascent of 5 mm following it. Five of the 2304 adverse tracks still passed, all with 1.4 mm noise. Reissuing all calibration drops, the extra check retained 375 of 375 matched initial events and 363 of 365 matched second events, and removed two unmatched second events. [Results](support.json). This was measured after locking the intervention. All reported motors used the original estimator. Future work should test guarded evidence on separate responsive histories. The estimator is for between-attempt feedback only. It cannot establish release or authorize motion.

Simulated sessions start from rest for every offer with no automatic movement to Ready modeled between offers. The [CL1965 observation](../cl1965_release_optics/README.md) has known false acceptances of supported balls. Independent physical stop, permission and supervision remain essential. This work does not validate wrist-only feedback, safe release, actual SO-101 response, cross-skill transfer or physical operation.

## From optical observations to direct rates

The [public reader](../../scripts/continual/speed_curve.py) takes delivered side marks with exposure stamps, the observed blade scale, pre-write encoder and reference positions and actual receipts. On completed attempts, consider at most 28 delivered optical observations, including up to seven kept before activation. Around each candidate turn, fit three samples on each side of the central exposure. Adding the gravity term to vertical ball positions turns each ballistic segment into a line. Find the intersection, undo the gravity offset for both velocities, and estimate local face velocity with a quadratic through three observed face heights. The instantaneous response estimate is the outgoing vertical speed relative to that face divided by incoming relative speed. The estimate assumes a 76 mm blade radius and ignores perspective variation, rotation at the contact point, spin and lateral speed. Measured gap, timing, fit residuals and the two neighboring face secants set continuous confidence. No true contact time, speed, reward or setup identity enters memory.

During [calibration](calibration-198100.npz) on 384 development offers there were 376 activations. With true contact used only for scoring, the mean absolute ratio errors on matched events one, two and three were .013, .025 and .078. Correlations were .980, .923 and .286. Use only the first two inferred turns and correct their mean bias by +.003 and −.009. An absent earlier turn can cause a later one to enter the wrong position. A match for this calibration means the nearest true event was within 35 ms after allowing 40 ms nominal optical age.

The [memory](../../scripts/continual/speed_curve_memory.py) estimates the apparent speed ratio at a 1.9 m/s approach, and how much it changes at a speed 0.6 m/s lower. Fit the two numbers together with prior .65 and zero slope. Retain weighted least-squares information with .74 forgetting on useful updates. The slope term gets stronger regularization than the level. Give the second inferred turn .6 relative weight. Independently retain an estimate of joint timing based on measured pitch response to acknowledged rates in four lag windows, using the shoulder and wrist contrast in [CL1968](../cl1968_rebound_error/README.md). If only one signal is informative, update it and keep the other. With no usable record neither changes.

At the next release, interpolate 24 learned 36-vectors continuously with Gaussian weights in estimated level, slope and timing. The level centers are .55, .63, .71 and .79. The slope centers are 0 and .047. The timing centers are −1, .05 and 1.10. Scale the interpolated coefficient change by `1 − exp(−2.2 I)`, where `I` is observed optical weight plus .07 times effective body-observation count. This hand-chosen attenuation is a heuristic. Add the change to the CL1956 broad rate coefficients. The first attempt always uses broad. The next direct pitch rates depend on current projected gap and speed, encoder motion, and actual issued positions and rates in [field_rates.py](../../scripts/continual/field_rates.py). No lookup of a motor role, hidden family, stroke phase, planner, probe or backpropagation. This updates a practiced motor from one attempt to another. No new skill is acquired in this comparison.

## Practice and cost

For [practice](../../scripts/continual/speed_curve_practice.py) generate 1536 setups with one chronological public trace through the responsive proxy from broad. 1492 offered useful records. On each setting use five independent further releases under a faster delayed side sensor. Compare six acquired hypotheses on the same releases to initialize direct gains near each response center. The hypotheses are [CL1956](../cl1956_field_rates/README.md) broad, Desk, quick, and CL1968 unconditional, timing-only and full feedback. This is offline teacher assistance. Warm start from the locally best mean coefficient change among these hypotheses. Improve all 36 feedback coefficients at each center by a local population search using shared offers and center-weighted outcomes. Each generation samples 56 future releases from the same practice bank, with 20 proposals and the current mean. Simulated peaks, upward speed, movement cost and penalties for displacing earlier returns guide training. The fast sensor omits the second view, grip and shutter. First public evidence alone supplies the practice state. Repeated updating is assessed on responsive transfer.

The unconditional comparator gets the same teacher data and 105 × 56 × 21 practice rollouts as the primary. The independently fitted flat comparator gets identical exposure with 12 centers and no dependence on incoming speed. Parameter counts differ. Exposure is matched by simulated offers. Initial conditional behavior was inspected on 384 pilot settings with some shared camera random sequences from practice, then on 48 responsive pilot histories. Only the locked fresh comparison supplies new evidence.

## Offline callback and reproduction

Initialize [speed_curve_memory.Memory](../../scripts/continual/speed_curve_memory.py) from `prior` and `gains` in [curve-198103.npz](curve-198103.npz). Create a fresh CL1958 `Session(memory.weights())` and a fresh `speed_curve.Trace()` per release. Give the trace the actual public observation, proposal and receipt at each read including waiting. Once the attempt is complete call `memory.update(trace.reading())`. Only this memory crosses attempts. Restore its checkpoint with the same coefficients and mode. The [simulation harness](../../scripts/continual/speed_curve_experiment.py) serializes each state to JSON and restores it before continuing. Equal weights on one offer can share the same responsive simulation. Otherwise every method receives a separate reissue. The deliberately mismatched comparison rotates public records within the same completed stage.

From repository root run `bash artifacts/cl1981_speed_curve/reproduce.sh --check` for the [study manifest](files.sha256), [input pins](inputs.sha256) and [tests](../../tests/test_speed_curve.py). Use Python 3.12, NumPy 2.5.4, OpenCV 4.12 and the [CL1725 environment](../cl1725_preparation_effect/README.md) with all donor and CL1958 dependencies. For complete regeneration in an independent checkout retain the Markdown and shell files here, start with the generated files and manifests in this directory absent, and run the [script](reproduce.sh) without `--check`. CPU 1 is selected. The scripts create new results exclusively. Times and archive hashes can differ when reproducing.

Measured cost **1772.11 CPU seconds** including the saved calibration, practice bank, teacher comparison, all three fits, pilots, responsive scoring, [report](../../scripts/continual/speed_curve_report.py), visual-support replay and missed-contact diagnosis, plus 63.62 seconds for the initial paired pilot that stopped at the overbroad assertion described in [the lock](COMPARE.md). This excludes ad hoc inspection, duplicate analyses, charts, compilation outside timers and tests.
