# CL1639 · Smoother commands with active cameras

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/rate_feedback.cjs) · [Active simulation](../../scripts/continual/rate_feedback.py) · [Audit](../../scripts/continual/rate_feedback_score.py) · [Results](results.json) · [Tests](../../tests/test_rate_feedback.py)

**The new rate controller cut rapid command reversals in half. With fresh camera feedback, updating the estimated arm response cost two powered hits against freezing it.** Reject as a replacement. Typical travel after stopping fell, while the largest movements remained substantial.

[CL1600](../cl1600_monotone_drive/README.md) learned a direct joint rate readout from prior simulations. [CL1601](../cl1601_recurrent_drive/README.md) reduced rapid turns on archived optical histories. Here all five joint references produce new motion, camera images and ball contacts. The three pitch changes use the forecast horizon, optical speed and revision, predicted response of each joint, current reference and preceding change. Quantize and constrain rate, acceleration, travel and available braking room. Keep the extra [CL1613](../cl1613_camera_brake/README.md) four-count bound when one missing read could end play. No backpropagation.

The learned arms start from the same table-derived response prior. One updates after each observed response and keeps those estimates through the next drop. The other freezes that response input. Both keep their other learning pathways. The original [CL1570](../cl1570_settle_credit/README.md) windows have been inspected before. Six drops and a hold occur in each of four setups. The two middle releases change both drift and material. All players activated on 21/24 drops and none of four holds.

| Player | Powered hits | ≥1 / ≥2 / ≥3 | Hits by phase | Rapid turns, sent / measured | Abrupt stops | Travel ° median / max |
|---|---:|---:|---:|---:|---:|---:|
| Original | 23 | 18 / 4 / 1 | 8 / 7 / 8 | 47 / 13 | 10 | .684 / 2.844 |
| Original plus cap | 22 | 17 / 4 / 1 | 7 / 7 / 8 | 48 / 13 | 0 | .682 / 2.341 |
| New updating | 20 | 14 / 4 / 2 | 4 / 7 / 9 | 22 / 12 | 0 | .148 / 2.717 |
| New frozen | 22 | 14 / 5 / 3 | 4 / 7 / 11 | 16 / 6 | 0 | .248 / 2.634 |

Only one first drop scored with either new controller, versus two for both earlier players. Updating gained a third powered hit on 157005 but lost the third on 157023 and two on 157024. The three differences occur in the restored phase. An overall improvement in that phase would not by itself show learning since the launches differ. The online model made 690 response updates. On common active intervals measured jerk per speed was 512 versus 521 s⁻² frozen and 516 with the original. Travel sums five-axis movement over 500 ms after a visual stop. This excludes right-censored records and extends a short tail using the verified actuator and unchanged hold. The recorded ordinary field counts all contacts, including passive ones. Powered scoring requires consecutive upward hits after the initial impact, exceeding 50 mm/s with ≥45 mm rise and impact before expiry.

Reconstruct the 588 updating and 575 frozen pitch choices in Python, including camera age and encoder updates. Replay the full 4,200 control reads from stored detector outputs and independently verify actuator responses. In the CL1616 environment run `python -m scripts.continual.rate_feedback G MODE` with G from 0 through 3 and MODE instant and fixed in a copy without generated outputs. Then run `python -m scripts.continual.rate_feedback_score G` for each group and again without arguments. Recorded CPU 414.47 s. No hardware or deployment changes.
