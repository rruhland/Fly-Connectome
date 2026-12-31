# CL2005 · What a single calibration retains

**Learning after each drop helped. Freezing the initial estimate of body timing did not improve play.** On 210 later fitted offers the joint and rebound updates together gave 296 powered returns vs 242 with the calibrated motor frozen. Updating the rebound alone with fixed body timing gave 292. The earlier [CL1992](../cl1992_edge_return/README.md) learner gave 293 with no calibration. Including the first offers, CL1992 led 338 to 337.

The weak-ball repetitions depended strongly on the modeled shoulder response. Five of six pairs came from one simulated installation. Original CL1992 also made all five there. Do not infer readiness for a real arm, a confirmed benefit of automatic calibration, or a recommendation to change the hardware.

[Protocol](PROTOCOL.md) · [Locked methods and evaluation](COMPARE.md) · [Roster](roster.json.gz) · [Steady histories](steady.json.gz) · [Results and movement](report.json.gz)

## First and later attempts

Each history starts with one additional [CL2002](../cl2002_small_excursion/README.md) simulated calibration except for the two CL1992 controls from rest. The first drop continues the actual state of this movement. Every later offer starts from independently restored Ready, carrying only public memory. This assumes a complete physical reset between offers. It provides no evidence that a real device can do so on its own. All movements are offline development simulations with a paired proxy camera, one simulated unoccupied exposure and a nominally level installation. There is no table-play knowledge here. The motors were learned specifically for bouncing.

On 42 fitted first drops the calibrated learner scored **41 returns with 24 openings, nine pairs and five triples** vs 45 with 23 openings, nine pairs and six triples from CL1992. The first-offer total advantage of CL2002 did not repeat on this smaller fitted panel. On 18 other arms the count was 39 vs 28. First-offer totals across all 60 histories were 80 vs 73.

The table counts only drops two through six on the fitted histories, 210 offers including five waits and one late activation. Score consecutive powered returns starting at impact two, with local upward face speed above 50 mm/s and at least 45 mm of observed rise before expiry. Last column uses 50 mm. Both thresholds count the same movements.

| Motor on later fitted offers | Openings | Pairs | Triples | Fours | Returns | 50 mm |
|---|---:|---:|---:|---:|---:|---:|
| Update body and rebound | 168 | 69 | 39 | 15 | 296 | 261 |
| Update rebound only | 170 | 69 | 38 | 13 | 292 | 261 |
| No updates after calibration | 130 | 63 | 34 | 13 | 242 | 222 |
| Latest evidence only | 162 | 65 | 39 | 17 | 287 | 260 |
| Rebound only, another calibration | 157 | 63 | 33 | 13 | 269 | 242 |
| CL1992 after blind movement | 166 | 71 | 38 | 14 | 294 | 259 |
| CL1992 from rest | 166 | 71 | 38 | 13 | 293 | 257 |
| Frozen CL1992 from rest | 121 | 59 | 28 | 13 | 224 | 211 |

Median one, longest six, no eights. By offer the fitted returns were 41, 60, 53, 62, 59, 62 with both updates vs 41, 52, 47, 50, 47, 46 frozen. On the second offer alone, updating gave eight more. Of the 210 later offers, 205 had earlier evidence available. Completed guarded evidence produced 203 updates.

* **Both updates vs frozen.** Forty openings gained, two lost. Nine pairs gained, three lost. Nine triples gained, four lost. Twenty-five histories scored more and four less. Net gain 54, or 46 deleting the single best history. The descriptive 95% interval from 10,000 matched resamples of whole histories was +25 to +82.
* **Both vs fixed timing.** Seven openings gained, nine lost. One pair gained, one lost. Five triples gained, four lost. Net +4 with interval −9 to +17. Fixed timing therefore failed the preferred-method criterion. The comparison of fixed timing with another calibration favored matching, +23 with interval +5 to +43.
* **Both vs latest.** Net +9 with interval 0 to +18. At 50 mm, one more total return with three fewer triples. Across all 300 later offers including the other arms, the regular learner reached 516 vs 500 with latest and 440 frozen.
* **Both vs CL1992 from rest.** Four openings gained and two lost, two pairs lost and none gained, two triples gained and one lost. Net +3 with interval −5 to +11. Against CL1992 after the same movement, +2 with interval −5 to +9 and no gain after removing the best history.

Each of the six quick installations gave five later offers. On these, updating both yielded 118 returns vs 107 with fixed timing and 114 with CL1992. The pilot's opposite ordering for quick arms did not recur.

## Weak contact is sensitive to the movement after a reversal

On 60 later weak and delayed weak offers there were 33 openings, six pairs, two triples and 41 total with both updates. Fixed timing gave 35, six, two and 43. CL1992 gave 33, six, one and 40. The calibrated frozen motor gave 23, three, zero and 26. Both updates gained 12 openings and displaced two vs frozen, with eight histories better and none worse. At 50 mm the six pairs fell to five and neither triple survived.

Only settings 30 and 50 produced any pairs with both updates. On 30, the apparent restitution was .6496 with no shoulder stopping disturbance. Its one qualifying pair disappeared at 50 mm. On 50, restitution was .6195 and the first bending frequency 27 rad/s. All five later offers made a pair at both thresholds. Two third powered contacts rose only 47 and 48 mm. The earlier [CL1959](../cl1959_soft_contact/README.md) longer weak runs also depended on this bending family.

In a [post hoc check](WEAK.md), repeat both settings with the same outcomes available only after each completed offer. Cross three signs of the CL1953 disturbance after a shoulder reversal, the original and a resampled proxy camera stream, and slightly softer contact. All original histories reproduced exactly. See [all reissues](weak.json.gz). Each entry counts pairs on five later offers with both updates, original / resampled delivery.

| Installation and assumed material | Negative disturbance | None | Positive |
|---|---:|---:|---:|
| 30, .6496 | 3 / 2 | 1 / 1 | 1 / 2 |
| 30, .6096 | 1 / 2 | 0 / 1 | 0 / 0 |
| 50, .6195 | 5 / 5 | 2 / 1 | 0 / 1 |
| 50, .5795 | 0 / 1 | 0 / 0 | 0 / 0 |

At the original 50 setting the favorable disturbance allowed five pairs under either camera stream, also with uncalibrated CL1992. With no disturbance and the original camera only one of two pairs survived at 50 mm with both updates. Across this selected panel of 120 later attempts, total powered returns were 150 updating both vs 151 with CL1992 and 141 frozen. No improvement claim follows from selecting the two settings that worked. The modeled disturbance can add or remove useful motion. Its direction and magnitude are uncertain on the physical arm.

## Unannounced changes and restoration

[Eight sources](change.json.gz) each generated three paired tests sharing the first three offers and all release conditions. Replace arm response, contact or both on offers four to six and restore on seven to nine. Each entry gives changed / restored total returns across 24 offers apiece. Original totals cover the same original 24 offers once.

| Motor | Original | Arm | Contact | Both |
|---|---:|---:|---:|---:|
| Update both | 41 | 46 / 33 | 22 / 39 | 20 / 31 |
| Fixed timing | 42 | 47 / 42 | 21 / 38 | 17 / 38 |
| Latest only | 42 | 48 / 37 | 24 / 36 | 29 / 36 |
| Frozen | 39 | 44 / 42 | 22 / 42 | 22 / 42 |
| CL1992 | 38 | 44 / 33 | 23 / 38 | 21 / 30 |

Across the changed stages latest alone reached 101 vs 88 with both updates. The first changed offers were 30 vs 29, the remaining two 71 vs 59. On restoration frozen reached 126 vs 103 with both updates and 118 with fixed timing. The first restored offers were 45 frozen, 30 updating both and 35 with fixed timing. These outcomes share eight sources. Older rebound and arm observations can interfere with rapid adaptation and return to previous conditions.

In the [restart stress](lag.json.gz) the first 20 histories retained the changed response to positive shoulder and elbow motion on all later releases. Both updates made 171 vs 175 under the independent reset. Fixed timing made 171 vs 169. A single 4-return loss accounted for the net change with both updates. This isolates a post-decrease response assumption in the simulator.

## What the public learner retains

Project the predicted signed responses of the completed CL2002 pulse to the [CL1981](../cl1981_speed_curve/README.md) timing scale. Estimate the same four impulse coefficients per pitch for each direction. Take the mean, then contrast early and late response and combine shoulder and wrist estimates. This computation issues no additional motion. Compared with timing from the actual first active public exchange, the calibration had mean absolute error .311 on 54 eligible records vs .823 neutral and 1.018 after swapping. On 37 fitted observations, .340 vs .824 and .842. This is agreement with an encoder-derived estimate, not measured mechanical truth.

The [public memory](../../scripts/continual/small_retain.py) interpolates from the acquired calibration motor to the CL1992 rate weights indexed by the estimated rebound level, slope and body timing. Confidence is one minus the exponential of −2.2 times accumulated optical evidence. The guarded CL1992 trace and aging updates remain. Both calibration treatments match this optical confidence and use identical initial rates. One uses timing from completed active exchanges. The other retains the original timing in both rate and steering calculations. The original CL1992 controls keep their earlier confidence rule. The [pilot](pilot.json.gz) rejected adding only the change from the neutral response at the estimated timing. No new rate fit, hidden context, contact labels, deployment search or backpropagation.

## Cost of movement

The one-time preparation cost 800 ms per calibrated history, 10.62 measured counts of summed absolute pitch travel and mean peak blade shift .98 mm, maximum 1.49 mm. Residual displacement at release averaged .029 mm and reached .127 mm. The following measurements cover all 300 later drops including eight waits. Each entry is issued / simulated measured movement at 30 Hz over two seconds. Last column shows mean / maximum blade travel in mm through the next 500 ms of held commands after expiration on activations.

| Motor | RMS speed, rad/s | RMS jerk, rad/s³ | Jerk per speed, s⁻² | Rapid turns/s | Held face travel |
|---|---|---|---|---|---|
| Both updates | .240 / .182 | 157 / 91 | 636 / 474 | 7.50 / 7.07 | 6.17 / 41.68 |
| Fixed timing | .236 / .179 | 154 / 89 | 630 / 467 | 7.35 / 6.95 | 6.07 / 41.68 |
| Frozen | .252 / .181 | 181 / 101 | 708 / 537 | 9.83 / 8.20 | 9.08 / 38.30 |
| CL1992 | .239 / .181 | 156 / 91 | 633 / 471 | 7.38 / 6.97 | 6.15 / 41.68 |

At measured speeds within 10% over the first 15 active intervals, jerk per speed with both updates vs CL1992 was 516 vs 515 on the shoulder, 428 vs 425 at the elbow and 431 vs 428 at wrist pitch on 286, 286 and 284 matched offers. Pan and roll held fixed. Against frozen the updated motor reduced mean jerk and late travel while increasing maximum held travel. These estimates cannot certify stillness or smoothness on hardware.

## Decision and reproduction

Keep the earlier learner as the reference. The one-time measurement predicted arm response and a fixed body estimate supported learning, but did not win the direct comparison. Recheck weak repetition across distinct settling directions and tune any new movement only on separate unsealed practice. No device, launcher, settings, protected evaluation or standard player changes.

From repository root run `bash artifacts/cl2005_small_retain/reproduce.sh --check` for [local checksums](files.sha256), [input pins](inputs.sha256) and [tests](../../tests/test_small_retain.py). To regenerate in an isolated checkout retain this directory's Markdown and shell files, the original CL2002 and its dependencies, and run without arguments with generated CL2005 artifacts absent. Use the CL2002 environment. The [analysis](../../scripts/continual/small_retain_report.py) reissues actual references from the correct initial state. Timing and archive hashes may vary.

Measured cost 258.62 CPU seconds including 236.37 for the pilot, locked panels and movement reissues plus 22.25 for the selected sensitivity checks. Excludes manual inspection, compiler subprocesses and tests. Numerical work on CPU 1.
