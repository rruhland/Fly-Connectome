# Did the learned left stroke rely on the paddle edge?

**Three of four practice wins show strong evidence of an edge strike.** Across the control step containing first touch, the estimated face pointed at least 17° above the actual velocity change in three wins. Among 36 original contacts at least 6 mm inside the rim, the largest absolute difference at touch was 3.73°. The fourth win has weaker evidence.

| TT1331 practice win | Face tilt during touch step | Tilt of ball velocity change | Estimated offset at first overlap |
|---|---:|---:|---:|
| 10816 | 40.7–42.9° | 23.2° | 82 mm |
| 7951 | 36.0–39.0° | 33.8° | 82 mm |
| 8285 | 40.1–42.1° | 22.2° | 86 mm |
| 12113 | 42.1–44.5° | 24.9° | 89 mm |

The offset projects the **ball center** onto a blade with 76 mm radius. A 20 mm ball radius permits edge strikes outside that circle. The [TT1331](../tt1331_native_motion/summary.json) receipts save encoder packets, touch step and departure velocity. They retain a digest of events, so the exact contact location is unavailable. Interpolate the [TT1065](../tt1065_rotary_transfer/summary.json) encoder map at eight samples within the recorded step, using the original incoming velocity and a short gravity arc from immediately before the original collision. Estimate first overlap with a 6 mm half-thickness disk. Vary the overlap threshold by ±3 mm. The three stronger cases remain outside 80 mm and the fourth falls to 75 mm. Angular comparisons use the forward and vertical components, with no gravity correction during contact.

Across 54 distinct camera and body prefixes in TT1303 and TT1280, two missed the blade and two lacked a bracketing encoder. Median reconstructed blade center error was 2.92 mm on the remaining 50. The 36 interior controls use the original recorded contact location relative to blade center. All of this evidence is retrospective. It suggests why [TT1332](../tt1332_left_stability/README.md) found fragile successes.

## A different way to prepare for these shots

Try **learning a low block from swing onset**. Start the shoulder and elbow moving down together. Teach the wrist to compensate for that bend while the base turns toward the ball. Give credit for repeatable legal departures on the interior of the face during training, then measure legal returns under small perturbations and on other launches. A direct player can use onset optics and encoder feedback. Keep all contact labels in training and evaluation.

The [static check](summary.json) tests whether a flatter swing can physically overlap these low arrivals. Of 21 TT1330 active approaches, 19 had an original contact and therefore a local flight segment to reuse. They came from 18 launch IDs. Use the onset camera's horizontal velocity to project x at y = −1.53 m, then set pan from that bearing relative to the calibrated base. Set wrist roll and bend to give a forward-facing normal with the indicated upward tilt. Compare keeping the last recorded pre-contact shoulder and elbow angles with setting both to their lower limits (−100° and −1.69 rad). Intersect each static face with the inbound gravity arc 26 mm from the face midplane.

| Crossings within 60 mm of center | 25° | 30° | 35° |
|---|---:|---:|---:|
| Prior shoulder and elbow | 0 | 1 | 3 |
| Both lowered | 5 | 12 | 15 |

At 30°, the lower posture gives 4/6 practice, 2/3 held and 6/10 transfer crossings. Those 12 postures had 6.2–8.5 control intervals to spare from onset for maximum-rate reference travel. Waiting until control six left −3.0 to +1.4 intervals, with six already outside that reference budget. This uses [TT480 reference increments](../../scripts/experimental/tt480_coach_fit.py) and the 0.8 rate cap. Actual encoder response can lag or overshoot. The geometry omits body and table clearance, achieved speed, whether the arm could track the posture and whether the ball would land legally. The illustrative 60 mm radius and inclinations were chosen during analysis. No new simulator trials, transfer scores or qualification claims.

Run `OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src .venv/bin/python -m scripts.experimental.tt1375_rim_audit` from the repository root. [Source](../../scripts/experimental/tt1375_rim_audit.py) · [Measurements and input hashes](summary.json)
