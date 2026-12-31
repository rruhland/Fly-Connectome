# CL1992 · Steering the next rebound toward the blade

**The controller kept more balls over the disk in simulation when the side camera was level. A 1.5° error in the starting angle erased the benefit.** Across 420 new releases with arm responses based on earlier Desk fits, it reached **67 triples vs 41** for [CL1981](../cl1981_speed_curve/README.md), 30 fours vs 15 and 116 pairs vs 107. Powered openings fell from 306 to 298. In the nominal weak group it still made no pairs. A higher-rebound setup and a reliable orientation reference mattered.

The [locked criteria](COMPARE.md) passed on the ordinary fitted panels. Retain the conditional simulation result. The angle reference is unverified in the user's setup, and there is no movement authorization or hardware result here.

[Question](PROTOCOL.md) · [Practice](PRACTICE.md) · [Controller](../../scripts/continual/edge_return_session.py) · [Guard](EVIDENCE.md) · [Study totals](summary.json) · [Inputs](inputs.sha256)

## What changed on new releases

All arms start at stationary Ready every attempt, without preparation. The three pitch joints retain the limits of ±34 counts, ±8 per 30 Hz read and ±4 change while active. Pan and roll hold. Across 600 new releases all registered a blade, 575 activated, two late. The median lead to first contact was 60 ms. The 25 waits remain in the counts. A powered return needs local upward blade speed over 50 mm/s and a measured rise of at least 45 mm before expiry. Count consecutive powered returns starting at contact two. No powered initial contacts. The primary median was one, best six, none reached eight.

Each [fresh history](steady.json.gz) uses the CL1958 responsive camera pair with the CL1965 research observation. Each idle side image goes through rendering, MJPG and the CL1994 detector. Subsequent exposures use a proxy with occlusion and release handled separately in the rendered check. For every offer physical contacts, expiry, waiting, receipts, encoder response, retained movement and memory updates follow that controller's actual simulated trajectory.

![Triples gained and lost across physical response families](triples.svg)

**All new settings.** Over 100 histories of six, 935 returns vs CL1981's 868. There were 54 triples gained and 14 displaced. At a 50 mm threshold, 856 returns and 125 triples vs 794 and 90. The first offers yielded 104 returns vs 101. The other 500 yielded 831 vs 767. Historical actuator responses alone fell from 98 returns to 93. Blended and faster actuators improved. [Results](steady-report.json.gz)

**Fitted responses.** 403 activations on the 420 primary offers. Compare seven families comprising 70 settings. Triples improved in the lively group from 16 to 22, moderate speed dependence from 12 to 24, and delay with a varied coefficient from 13 to 21. No triples elsewhere in these seven groups. The primary made 28 openings vs 29 in the nominal weak group and 29 vs 29 with extra delay on weak rebounds. The strong damping group made 36 vs 39. A higher peak requirement reduces the number of qualifying runs.

| Treatment on 420 offers | Openings | Pairs | Triples | Fours | All returns | 50 mm triples | 50 mm returns |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1992 active correction | 298 | 116 | 67 | 30 | 525 | 60 | 472 |
| CL1981 | 306 | 107 | 41 | 15 | 476 | 36 | 420 |
| CL1981 + evidence guard | 306 | 107 | 41 | 15 | 476 | 36 | 420 |
| Fixed broad | 254 | 101 | 41 | 14 | 417 | 39 | 379 |
| Initial correction before fitting | 297 | 122 | 60 | 30 | 521 | 55 | 467 |
| Stationary tilt, separately trained | 306 | 117 | 53 | 25 | 509 | 48 | 451 |
| Mask moving lateral evidence | 297 | 115 | 58 | 26 | 507 | 52 | 456 |
| Mask stationary tilt | 305 | 105 | 44 | 11 | 473 | 41 | 418 |
| Reverse all lateral evidence | 303 | 92 | 25 | 7 | 429 | 22 | 375 |
| Reverse tilt only | 300 | 90 | 29 | 8 | 430 | 27 | 380 |
| Reverse moving evidence only | 298 | 112 | 53 | 23 | 497 | 51 | 448 |
| Freeze across attempts | 242 | 108 | 52 | 21 | 429 | 50 | 392 |
| Freeze displacement response | 293 | 117 | 58 | 25 | 503 | 48 | 436 |
| Freeze original power rates | 247 | 110 | 68 | 32 | 467 | 63 | 423 |
| Add ±1.5° angle error | 298 | 114 | 37 | 10 | 465 | 34 | 415 |

Against CL1981, one opening gained and nine lost, 15 pairs gained and six lost, **33 triples gained and seven lost**. At 50 mm, 32 triples gained and eight displaced. For total returns 13 of 70 histories improved, 13 worsened and the rest tied. For triples, 11 improved and two worsened. From 10,000 paired resamples of whole histories the descriptive 95% intervals were +9 to +98 for the net gain of 49 returns and +9 to +45 for the net gain of 26 triples. Deleting the single most favorable history for each metric left gains of 36 returns and 21 triples.

## What the controller learned

Previous feedback changes both the acquired power coefficients and the strength of active correction. The first offer always has the same command history in the fully frozen and learning treatments. Fitted return totals by attempt were 63, 89, 84, 100, 98, 91 with feedback vs 63, 74, 69, 74, 74, 75 frozen. Against no updates, 59 openings gained and three lost. Updating only the correction gave **one more triple** than updating both, with 51 fewer openings and 58 fewer total returns. The extra power adaptation helped initial success and total much more than longer runs.

Of 403 fitted activations, 400 produced guarded updates. These include 393 with two supported turns. The first estimate is necessarily absent before the first release. Across 342 fitted offers at least one prior update was available. Applying the evidence guard alone did not change the fitted scores.

The idle-angle observation accounts for most of the lateral effect. The fully trained correction added 14 triples over separate practice using the idle observation alone, gaining 20 and displacing six. Against masking moving lateral observations on the same learned weights it gained 17 and displaced eight. The corresponding total-return differences were +16 (interval −11 to +45) and +18 (+3 to +34). Only four more returns than the hand-initialized correction, and one fewer after omitting the best setup. The initialization itself made three pairs on the nominal weak group, all lost in the new fit. This is weak evidence for the value of the extra fitting in aggregate.

## Reaching the fourth contact

![Reissued fourth crossings and recovered triples](recovered.svg)

**Earlier misses.** On all 600 [reused CL1981 offers](earlier.json.gz) the earlier commands, measurements, hits, powers, retained travel, observations, learned state and rate weights reproduced exactly. The new rule gave 1005 returns and 152 triples vs 943 and 125. For the earlier 420 fitted offers the score rose from 536 returns and 48 triples to 588 and 71. One opening gained, five lost, 21 pairs gained, five lost. The static tilt fit achieved 585 returns and 69 triples, close to the active model on this set.

Inspect the same 42 earlier pairs missing another contact. Replaying their commands locates every previous miss at the same position as in [the CL1981 diagnosis](../cl1981_speed_curve/losses.json). The new motor made that contact in 35 cases and powered **24 new triples**, 22 at the stricter height. Nine fourth contacts lacked speed or rise, two other releases had already lost the powered sequence, and seven crossed outside the disk. Median distance to center was 98.0 mm before and 49.9 mm after, 40 closer and two farther. Counting the whole earlier fitted set, 30 triples gained and seven displaced. [Positions and displacements](earlier-crossings.json.gz)

**Fresh misses.** On the 420 fresh fitted offers CL1981 lost the disk after a pair 35 times and the new motor 15. Of those original 35 late misses, 17 became triples, also at the higher threshold. Another six gained triples came from a previously short or slow fourth contact. The remaining ten gained triples had not made a powered pair previously. Among the seven lost triples, three lost disk coverage, three fell short and one lacked upward speed.

On the 101 fresh offers where both made pairs, the fourth contact count rose from 69 to 89. Median absolute sideways velocity of the ball after contact two fell from 68 to 44 mm/s and after contact three from 121 to 77 mm/s. At the fourth crossing, median absolute Y displacement fell from 51.6 to 35.7 mm while X barely changed, 15.6 to 15.7 mm. Median radial distance fell from 56.4 to 48.0 mm. The radius decreased on 68 and increased on 31 of these releases.

Coordinates at each impact or disk miss are relative to the moving face. Tangent X follows the normalized vector `(nz, 0, −nx)` for blade normal `n`. Tangent Y is `n × X`, approximately horizontal in the side view. [Reissue](../../scripts/continual/edge_return_crossings.py) · [Fresh traces](steady-crossings.json.gz). Geometry is available solely to the scorer. These matched subsets describe how the result arose and should not be used to predict a success rate on a new release.

## Strong drift, spin and changes of setup

On [360 additional offers](pressure.json.gz) with larger tilt or spin and combinations outside ordinary training, 343 activated. The correction did **not** preserve overall performance. There were 358 powered returns, 261 openings, 65 pairs and 21 triples vs 372, 280, 60 and 20 with CL1981. One opening gained and twenty displaced. Ten triples gained and nine displaced. The stationary tilt fit made 369 returns and 20 triples. At 50 mm the active method made 336 returns and 21 triples vs CL1981's 348 and 19. Over the first half second of hold, mean measured joint path was 11.89 vs 14.04 counts.

For ±4° tilt under stronger rebound, the correction made eleven pairs vs zero but openings fell from 52 to 45. With a level blade and strong spin it made seven pairs vs eight. With tilted blade and reinforcing spin, two vs zero. The combination with opposing signs produced 17 vs 19 triples and 125 vs 140 total. Neither weak-contact group produced pairs. The direction seen at Ready does not predict the change in sideways momentum under arbitrary spin.

The [switch panel](switch.json.gz) used 16 histories of four offers on A, four on B and four back on A. Change orientation, spin, elasticity or actuator response without notice. There were 187 activations out of 192, two late. The idle image is renewed every time and can reveal a tilt change directly. A static view cannot reveal a change of spin.

| Treatment | Returns A / B / A | First offer of each stage | All returns | Triples |
|---|---|---|---:|---:|
| Active correction | 113 / 79 / 114 | 25 / 16 / 29 | 306 | 34 |
| Stationary tilt fit | 110 / 84 / 103 | 25 / 19 / 23 | 297 | 36 |
| Frozen across attempts | 103 / 86 / 89 | 25 / 19 / 19 | 278 | 25 |
| CL1981 | 75 / 73 / 70 | 21 / 17 / 15 | 218 | 5 |

On the shifted stage, active feedback fell behind the frozen intervention. On restoration it finished ahead. Under spin-only changes it made 52 vs 51 returns and one triple each compared with CL1981. The benefit did not extend to reliable detection and handling of changed spin.

## Camera alignment changes the conclusion

Mean absolute idle-angle error was .067° in the main panel, with no axial camera roll. The predeclared ±1.5° bias reduced fitted totals from 525 returns / 67 triples to 465 / 37. Masking the idle estimate yielded 473 / 44. Over all 600, the bias gave 842 / 89, behind the earlier motor's 868 / 101.

A [supplementary test](ROLL.md) applied the 28 [CL1994](../cl1994_ready_orientation/README.md) angle errors on level paddles under independent camera roll. Cycle these errors over the same settings, one per setup for six attempts. At 420 fitted offers, **413 returns and 32 triples**. Across 600, 717 returns and 62 triples. Only the idle estimate changed. The moving image stream was still aligned. [Full outcomes](roll.json.gz)

Even the smaller installation error reverses the apparent benefit. The simulated level side image is a strong prior about drift direction. A level installation or a reliable independent vertical reference has not been established for the user's arm. The initial angle also cannot identify spin.

## Rendered camera replay

Reuse six steady histories and render both native MJPG streams with the simulated pinch and withdrawal. Across [36 offers](images.json.gz), all registered a blade and 35 activated, none late. The proxy had one extra activation. Regrading the same settings separately gives the following results. Each entry shows all powered returns / triples.

| Observation | CL1992 | CL1981 | Stationary tilt fit |
|---|---:|---:|---:|
| Proxy, 36 offers | 70 / 13 | 74 / 11 | 81 / 15 |
| MJPG, 36 offers | 74 / 15 | 68 / 10 | 73 / 14 |
| MJPG, 30 fitted | 57 / 11 | 55 / 8 | 61 / 11 |

In rendered play the primary gained five triples and displaced none vs CL1981. On the fitted subset the stationary fit tied the new method on triples and made four more powered returns. On the six weak offers, one opening with either the new rule or CL1981, three with the stationary fit, no pairs. No independent physical confirmation follows from this small overlapping sample.

## Whole-arm motion

[Reissue](../../scripts/continual/edge_return_report.py) evaluates all five axes on the 600 fresh offers at 30 Hz. Mean issued / measured values over the whole two-second window, including waits. The last column reports average / maximum measured joint path in counts over the first half second holding the final target. Endpoint travel includes the actual continuation when expiry precedes the end of the window.

| Treatment | RMS speed, rad/s | RMS jerk, rad/s³ | Jerk per speed, s⁻² | Rapid turns/s | Held travel |
|---|---|---|---|---|---|
| CL1992 | .236 / .177 | 154 / 87 | 625 / 464 | 7.39 / 6.64 | 4.31 / 38.66 |
| CL1981 | .239 / .178 | 156 / 88 | 624 / 468 | 6.79 / 6.44 | 6.23 / 40.24 |
| Static tilt fit | .239 / .178 | 156 / 88 | 625 / 469 | 7.06 / 6.66 | 5.44 / 39.94 |
| Frozen across drops | .244 / .174 | 169 / 93 | 665 / 510 | 8.94 / 7.35 | 6.87 / 38.66 |

The new motor issued a changed reference on 452 releases relative to CL1981. Comparing with CL1981's contact-two time, 411 changed commands and 373 changed rounded encoder positions before then. Median lag from a command change to a measured change was two reads.

At matched measured speeds within 10% over the first 15 active reads, 550 offers showed measured jerk per speed 449 vs 459, and rapid turns 10.10/s vs 10.33/s. Matching each pitch separately, jerk per speed was 514 vs 527 on the shoulder (510 offers), 424 vs 432 at the elbow (540) and 436 vs 447 at the wrist (520). In the whole window rapid turns increased. No general reduction in reversals.

The last reference reached a limit on 402 offers vs 516. During the first half-second of holding after activation ended or the horizon was reached, the face traveled an average / maximum 6.03 / 38.65 mm vs 7.89 / 44.85 mm with CL1981. The largest pitch excursions outside the start–end interval were 4.40 / 3.70 / 2.10 counts vs 4.35 / 3.79 / 2.43. A quieter mean is compatible with substantial movement and a slightly worse peak on one axis. Sampling can miss faster excursions.

## How the active correction works

The stationary input is a [CL1994](../cl1994_ready_orientation/README.md) estimate from an empty side exposure before the first read. Its sign comes from a projected circular paddle under the assumption of a level camera. The two moving inputs are horizontal ball offset from the visible face center and horizontal ball velocity in the fixed side image. A moving blade can change the first without changing the second. Scale pixels by the measured major radius and the assumption of a 76 mm disk. For fresh exposures smooth velocity with 45% new evidence. Use the unchanged CL1958 observer for vertical gap and speed.

The [22 learned parameters](../../scripts/continual/edge_return_shift.py) produce three continuous displacements in pitch counts. Normalize angle, offset and velocity by 40 mrad, 50 mm and 130 mm/s. Clip at two units with each sign. Each pitch gets independent weights on signed and absolute tilt, signed velocity, signed offset, tilt times prior timing, and absolute offset. A sigmoid determines the strength of this correction. It reads the CL1981 estimate available before the current offer, with no future observations. The fitted logit has intercept −.11, plus confidence times a weighted sum of normalized level, slope and timing. The three coefficients are 3.85, −.05 and 1.73. Normalize level as `(ratio − .65) / .05`, slope by .04 and clip confidence-scaled features at two units. Estimated level and body response therefore have more effect than slope on the strength applied here.

At each enabled call the [motor](../../scripts/continual/edge_return.py) takes 40% of the difference between desired and accumulated displacement, limited to ±4 counts. Evaluate the previous [CL1981](../cl1981_speed_curve/README.md) rate coefficients in the shifted coordinates. Subtract the accumulated displacement from both current references and encoder positions and its last increment from their velocities. Add the new displacement increment to the resulting rates. Impose the actual bounds relative to Ready, reserving room to brake. Only accumulate the part of each increment that survives these limits. On altered receipts discard the proposed increment for the affected pitch. Actual references always come from the public exchange. All offset state starts at zero and expires with that attempt. The learned power motor works in every variant, except where a comparator explicitly freezes its weights.

There is no commanded trajectory, pose preparation, hidden skill identifier or simulation access in the [public callback](../../scripts/continual/edge_return_session.py). Steering is acquired in practice. Between attempts only the earlier relationship between rebound and joint lag is updated from observations. A new grip or shifted camera may change the visible angle without a change notification. The idle image is measured again at each start. No new skill acquisition, table retention, wrist-only learning or physical operation has been validated.

## Which observations can update memory?

A gravity fit on two short windows can report a false turn even when the ball mark is stationary. The [initial check](guard.json.gz) required measured descent of 11 mm and ascent of 10 mm on each side of the visual low. It rejected all 2304 earlier adverse records. Yet 51 of 2304 noisier examples with 2.5 or 4 mm noise survived.

Before practice require two distinct samples on each side of the first candidate minimum, each within 140 ms of the estimated turn. The maximum descent and ascent must reach 25 mm and 18 mm respectively and the other samples must reach half these distances. Keep the 11 / 10 mm check on later evidence. If the first candidate fails, skip the update including all encoder evidence. [Code](../../scripts/continual/edge_return_evidence.py) · [Amendment](EVIDENCE.md)

Across 13,824 deliberately adverse tracks, including 5760 additional tracks after setting the stronger requirement, no records passed. On 384 recalibrated public observations the new filter retained 374 of 375 earlier matched first turns and 359 of 365 matched second turns. Both unmatched second turns were rejected. [Results](evidence.json.gz). These artificial marks test one known failure mode. They do not measure error rates during play, exclude hidden support or establish that the blade may move.

## Practice

The [development design](PRACTICE.md) used the entire earlier CL1981 practice and pilot bank. For each installation replay the initial broad motion to obtain guarded evidence. This produced 1487 usable records in 1536 practice settings and 371 in 384 pilot settings. Use all five other releases per setting on a cheaper delayed camera model. A [first comparison](sweep.npz) favored accumulating the change only to the extent it survived clipping. Stronger compensation initially cost weak openings.

Use the CL1994 practice error distribution for idle bearing and supplement with a fixed random offset per setting, standard deviation .004 rad. For 18% of the training releases discard prior measurements to include first attempts. The [population search](../../scripts/continual/edge_return_fit.py) compares 20 candidate vectors, their mean and an unchanged baseline on the same 50 releases at each of 128 updates. This is 140,800 scored practice attempts per fit. Utility counts consecutive actual peaks and margins at 45 and 50 mm with movement costs and explicit penalties for losing earlier openings, pairs and triples. Practice uses simulated contact and motion outcomes. No gradients or simulated labels enter the acting law.

The [active fit](fit-all-199203.npz) and [stationary tilt fit](fit-tilt-199203.npz) received identical exposures, initial parameters and update counts. Select from the repeated development pilots described in [the comparison lock](COMPARE.md), then keep both final means and compare on new data. All prior work is unsealed development.

## Offline replay

Use [edge_return_session.Session](../../scripts/continual/edge_return_session.py) with `memory.weights()`, the `gains` vector from [the fit](fit-all-199203.npz), `memory.estimate().values()` and `empty` set to the public unoccupied side exposure available before the first read. Use the [CL1981 memory](../../scripts/continual/speed_curve_memory.py) with its original prior and coefficients. Create [a fresh trace](../../scripts/continual/edge_return_evidence.py) and session per attempt. Continue passing public observations, proposals and actual receipts to the trace during waiting, play and expiry. After completion call `memory.update(trace.reading())`. The [simulation harness](../../scripts/continual/edge_return_live.py) checks serialization and restoration. It replaces the engagement observation with CL1965 research cues. They can accept supported descents. Separate physical authorization, attendance and stop protections are essential.

From repository root, `bash artifacts/cl1992_edge_return/reproduce.sh --check` verifies [checksums](files.sha256), [100 input pins](inputs.sha256) and [tests](../../tests/test_edge_return.py). Use the CL1725 environment with Python 3.12, NumPy 2.5.4, OpenCV 4.12 and all original CL1981 and CL1994 inputs. For regeneration in a separate checkout keep the Markdown and shell files here, start with generated outputs and manifests absent and run [the script](reproduce.sh) without `--check`. Output creation is exclusive. Timing and archive hashes may vary.

Measured cost 1546.96 CPU seconds including guard tests, practice reissues, fits, pilots, transfer, motion checks, disk reissues and the supplementary camera-error diagnostic. Excludes ad hoc inspection, compilation outside timers, charts and tests. One CPU for numerical work.
