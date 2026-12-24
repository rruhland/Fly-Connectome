# CL835 · The second impact alone cannot explain the higher whole-flight motion rates

[Protocol](PROTOCOL.md) · [Actuator replay](../../scripts/continual/matched_rebound.cjs) · [Analysis](../../scripts/continual/matched_rebound.py) · [Scores](results.json) · [Tests](../../tests/test_matched_rebound.py)

**At matched second impacts neither excess median rate persisted.** [CL834](../cl834_crossed_desk/README.md) still fails its whole-offer movement screen. Restricting to the same opportunities and phase changes the question. This study cannot distinguish the contribution of later strikes, selection of surviving trajectories and different durations to the full comparison.

## Equal windows, original response

Use each recorded second contact to select the nearest 30 Hz read for offline analysis. Inspect six intervals on either side. Separately examine six intervals after expiry. Reissue preparation and all commands, verifying every measured sample in all 72 histories including waits. Use [CL712](../cl712_motion_quality/README.md) metrics. Speed denotes RMS across active intervals. Rate is reversals per moving second. Jerk is divided by speed. All three medians omit inactive intervals or histories. Path includes all histories. Turns are totals per axis in pan, shoulder, elbow, wrist, roll order.

| Window and controller | Moving / available | Speed °/s | Rate | Jerk / speed s⁻² | Path ° | Turns | Worst rate / jerk per speed |
|---|---:|---:|---:|---:|---:|---|---:|
| Strike, zero | 14/14 | 13.48 | 15.0 | 741 | 5.08 | 0,15,29,26,14 | 17.5 / 992 |
| Strike, visual | 14/14 | 14.18 | 15.0 | 700 | 5.37 | 0,17,31,28,15 | 25.0 / 989 |
| Strike, visual frozen | 14/14 | 13.99 | 15.68 | 625 | 5.12 | 0,19,28,28,14 | 20.0 / 991 |
| Hold, zero | 7/8 | 10.49 | 0 | 570 | 1.38 | 0,1,2,0,0 | 7.5 / 1355 |
| Hold, visual | 8/8 | 8.40 | 0 | 711 | 1.33 | 0,4,0,0,0 | 10 / 1848 |
| Hold, visual frozen | 8/8 | 7.82 | 0 | 409 | 1.26 | 0,2,0,0,0 | 7.5 / 899 |

Strike eligibility was 15, 16 and 16. Exclude 83401, 83406, 83410 and 83411 from this comparison only. Reversal rate rose on five paired strikes, fell on one, and tied on eight. Jerk per speed rose on five and fell on six. Comparing the two 200 ms halves separately gave equal medians of 10 before and 15 after. After contact five had higher reversal rates with alignment and none lower. The elevated worst rate on 83413 warrants attention.

Hold eligibility was 13, 9 and 10. The common eight were 83405, 83406, 83409, 83412, 83413 and 83416–83418. Equal target positions throughout. Median paired change in jerk per speed was zero across seven moving pairs with three positive and three negative. The worst visual value occurred on 83405 and greatest path was 2.19° on 83406. These few examples cannot establish a general increase.

## Remove the recurrent disturbance on identical requests

Quiet stroke rate medians were 15.0, 15.0 and 16.93 per moving second, jerk per speed 653, 616 and 533. Across the matched holds, shoulder turns fell from four to one on the adjusted updating arm. Its median hold jerk per speed remained 626 against 513 without alignment and 358 frozen. The model includes a recorded perturbation with uncertain realism. This removes it from a fixed trace with original scoring windows. It does not predict what the ball or learner would do if the physical response changed.

**Next** separate reversals from ongoing planned movement after impact and compare later contacts at equal opportunity. Check the cost of the last few writes before expiration against subsequent movement, using successes, misses and speed controls. Preserve the unmodified first strike as a comparator. No physical inference or deployment recommendation.

Run `python -m scripts.continual.matched_rebound` with Node, the public Desk 65 object and CL834. About 4.32 CPU seconds including Node.
