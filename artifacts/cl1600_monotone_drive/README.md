# CL1600 · Learning whether to dip before the second impact

[Protocol](PROTOCOL.md) · [Motor and training](../../scripts/continual/monotone_drive.py) · [Weights](fit.json) · [Evaluation](../../scripts/continual/monotone_drive_score.py) · [Results](results.json.gz) · [Tests](../../tests/test_monotone_drive.py)

**The unrestricted learner cut rapid measured turns from 53 to eight on the two development screens.** It lost one powered hit overall, four against the sum of each offer's least favorable score and more movement remained after expiry. Restricting preparation to a rising or level motion cost twelve hits overall. Neither passes.

The [reachable-motion calculation](../cl1596_early_reserve/README.md) permitted substantial early lift in three of four groups. Here neither readout was asked to reproduce the physical player's trajectory. Both learned from strike outcomes. Unlike [CL1583](../cl1583_position_motor/README.md), this actor issues pitch rates from activation. It uses the public camera encounter estimate throughout the motion, including the first revision. The initial reference, response, approach speed, rebound estimate, indicator of a ratio different from .55 and axis modulate 18 normalized time functions. Use a 144-coefficient rate output with rate persistence .32 and position feedback −.10. Keep braking and rate limits. The constrained variant clips downward pitch rates to zero before the second-strike transition. This describes commanded pitch, not measured vertical velocity.

Start with regularized imitation of the full archived rates, then use 40 rounds of mirrored population search, 34 candidates per round and seven elites. Score bounded commands under zero and both signs of a recurring disturbance. Include motion, displaced prior wins and contact margins. The 56 practice histories have 44 distinct launch seeds. Use the same launch set twice on two contact laws from [CL1557](../cl1557_flight_exchange/README.md). These are fixed observations and evaluator-side changes of the mechanical response. The camera, previous actuator estimates and other axes describe the archived movements.

| Panel and player | Powered / worst by offer | Runs to one / two / three | Median lift at 200 ms, mm | Measured rapid turns | Speed °/s | Jerk per speed s⁻² | Peak after stop ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| Practice original | 54 / 48 | 46 / 8 / 0 | −16.8 | 56 | 17.08 | 546 | 3.11 |
| Practice rising | 48 / 47 | 44 / 4 / 0 | +1.3 | 37 | 14.38 | 525 | 2.01 |
| Practice free | 64 / 59 | 46 / 14 / 4 | −22.5 | 21 | 18.02 | 444 | 2.70 |
| Constant original | 20 / 19 | 20 / 0 / 0 | −17.4 | 25 | 17.00 | 555 | 2.06 |
| Constant rising | 15 / 13 | 15 / 0 / 0 | +1.0 | 17 | 14.18 | 521 | 1.28 |
| Constant free | 20 / 17 | 19 / 1 / 0 | −22.2 | 5 | 18.84 | 440 | 2.95 |
| Combined original | 24 / 22 | 18 / 6 / 0 | −17.4 | 28 | 16.54 | 565 | 2.45 |
| Combined rising | 17 / 17 | 17 / 0 / 0 | +1.1 | 12 | 13.93 | 538 | 1.31 |
| Combined free | 23 / 20 | 16 / 7 / 0 | −22.2 | 3 | 18.35 | 416 | 2.95 |

The rising learner largely deferred early movement. Neither new player entered the recorded median lift band. The free learner increased the dip by about 5 mm, gained a pair on 155530 constant and another on 155513 combined. It displaced three hits on the installation with reference −5. Changing the rise threshold to 40 mm gave 23 vs 21 constant and tied 27 on combined. The 45 mm threshold stands. Neither player reached four on any panel. The free learner failed one of four first drops on combined and kept all four on constant.

Run `python -m scripts.continual.monotone_drive` and `python -m scripts.continual.monotone_drive_score` in that order with new outputs absent. CPU 77.22 and 4.63 seconds. [CL1601](../cl1601_recurrent_drive/README.md) closes the encoder feedback loop.
