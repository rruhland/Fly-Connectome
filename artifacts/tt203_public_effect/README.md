# TT203 learn from actual public ball movement rather than contact proximity

The six TT199 residual pairs made enough new contacts to reveal a sensor opportunity but supplied no real legal-return gradient. TT203 asks whether the signed movement of the real ball after each causal action can supply it. Closed-loop receiving still uses only the ordinary RGB, encoders and commands. Extra observations are practice reward evidence after the moved ball, not privileged receiver inputs.

First, the exact TT199 action tapes were rerun through the original native body and physical random opponent. A fixed-camera stereo burst starts at a genuinely observed inbound motion past y = −.73 m and runs at 60 Hz up to 510 ms. Neither the recorded true contact nor the recorded outcome determines the camera times. The same cameras can see a fitted short ballistic kink around the encoder-derived paddle area. Media are scored as either a detected deflection or a sufficiently supported continuous passing track. Absent/doubtful observation is unknown, not a synthetic failed or paid contact. Native ball velocities recorded separately grade the sensor only.

The detector yielded 25 usable measured deflections from 26 actual racket interactions in 28 literal signed trajectories. The 25 optical departures had median 3-D error **.071 m/s** relative to independent native separation. All four materially distinct supported paired signs agreed with the native audit, including one on the previously untouched 15035 left-side arrival. Two genuinely untouched branches produced continuous passing tracks. One weak 12116 deflection was classed as no detectable bend. That is a detector limitation, not evidence that this arm did not touch. The resulting data pass the frozen optical gate. [Same-tape photos and optical estimation receipts](public-calibration.json.gz)

## Signed progress and actual training

The direction to learn is prescribed by optically measured departures from earlier, release-disjoint genuinely paid strokes, conditioned on similar observed incoming optical velocity and camera-estimated height. The teacher gives a signed scalar for the measured velocity-change component along that paid direction, downweighting transverse deviation. An observed unbroken track contributes no velocity change. Unsupported observations do not create a score preference. High movement toward the arm or floor cannot earn a high progress reward just because the paddle touched.

One BGS-format gradient adds this public scalar to the actual scored-return and real-answer reward on the same 12 antithetic pairs. A control permutes/sign-flips the same directional gradient with identical weight norm. The reward-only fit remains the literal ordinary actor because all TT199 true payoff differences were zero. No native velocity or position label enters the fit. The exploratory residual envelope grows 1.85× only off an active robust stock plan. Actual robust protection constants and limits stay unchanged. Six release-distinct real first offers assess the two frozen overlays and the ordinary actor on the same actual inbound ball. None of these six supplies a training gradient. All whole-law prospective games remain independent if the evidence merits opening them. [Preassigned native control and gain rules](learning.protocol.json)

## Matched native transfer

| Untouched source receive | Reward-only stock | Signed public progress | Shuffled progress |
| --- | ---: | ---: | ---: |
| 6299 | Miss | Miss | Miss |
| 12866 | Touched miss | Touched miss | Touched miss |
| 12192 paid low wing | Paid and answered | Paid and answered | Touched miss |
| 9060 paid routine | Paid and answered | Paid and answered | Paid and answered |
| 11133 | Whiff | **New paid and answered** | Whiff |
| 4317 | Miss | Miss | Miss |
| **Paid and actually answered** | **2** | **3** | **1** |

All six inputs preserved the same real first far contact and near bounce. The frozen signed arm changed 26–30 actual precontact clocks on each of these, .0336–.0562 RMS normalized rate. On 11133 the first actual command changed at clock 52. The real signed blade contact came at radius 70.45 mm, a firm score but still a rim, at 1.3104 s. The ball separated at (−.088, 2.707, 3.392) m/s, landed at far y = +.135 m, and received an ordinary actual answer back to y = −.816 m. Exact independent replays of this fork and the separately informative 12192 paid/failed controls checked 5,915 articulated CAD solver states without penetration. The true forward rules all stayed unchanged. [Six native forks](native-matched.json.gz) · [Independent mechanical proof](independent-native.json)

This is positive one-off physical transfer from a public signed movement reward on an untouched receive, not an estimate of stocking generality or the effect of a curriculum filled with easier rendered targets. Comparison of the signed and shuffled arms holds the parameter norm fixed, not the exact issued rate norm. It earned the six already fixed broad complete point pairs with new opponent draws, with no recalibration from those returns. [Full-law protocol](whole.protocol.json)

## Unfiltered full-law test

| New opening/draw pair | Ordinary | Signed progress |
| --- | ---: | ---: |
| 13250 | 0 | 0 |
| 13603 | 18 | 2 |
| 4205 | 3 | 4 |
| 15777 | 2 | 3 |
| 7776 | 6 | 7 |
| 6266 | 11 | 2 |
| **Total** | **40** | **18** |

All twelve points ended naturally, against identical assigned continuously random reactive opponent laws. Both controllers had the same true first incoming contact and bounce on every release and agreed on every first return's payment. Longer rallies nonetheless diverged after the new outputs changed subsequent actual received balls. Three one-return gains are outweighed by losing 16 and 9 returns on the two other previously long rallies. The predeclared expansion gate failed. This rejects broad deployment of this frozen residual, not the controlled 11133 stock correction or the availability of an optically measured progress signal. None of the full results updates a weight or earns a long-rally milestone. [Actual full native control tapes and course decision](whole.json.gz)

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
nice -n 5 python -m scripts.experimental.tt203_full_courses proof
python -m pytest -q tests/test_tt203_public_effect.py
```
