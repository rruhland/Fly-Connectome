# CL662 · Good timing concealed errors in direction and speed

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/optical_exchange.py) · [Reissue](../../scripts/continual/optical_exchange_score.py) · [Scores](results.json) · [Diagnostic](../../scripts/continual/optical_errors.py) · [Contact errors](errors.json)

Rebuild the joint memory from the first two active [CL647](../cl647_interleaved_play/README.md) games before each simulated drop. Keep the learned response to incoming speed, visible survey correction, fixed plane clearance, ready posture, encoder control and quantization. Use the [CL661](../cl661_optical_motion/README.md) forecast with raw views and no supplied flight law. Use no predicted XY target, supplied departure or prescribed rise. The table features underlying the motor prior have their own assumptions including optical filtering. This replaces only the incoming forecast at drop time.

| First pair | Learned | Frozen joints | Constant | Fixed gravity | Stationary |
|---|---|---|---|---|---|
| Present | 6, 3, 5, 6 | 6, 3, 5, 6 | 3, 6, 6, 2 | 6, 3, 13, 8 | 3, 2, 2, 3 |
| Missing | 6, 2, 7, 8 | 6, 2, 7, 8 | 3, 2, 2, 5 | 6, 2, 2, 10 | 3, 2, 2, 3 |

Stop this substitution. Learned scored 20 vs 30 normally and 23 vs 20 with initial detections withheld. Eight of ten lost flights on the normal schedule came from one release. Body updates tied frozen on all eight. Every learned run issued a command before contact. Measurable encoder divergence appeared 6.25 ms before contact normally and on zero omitted-view drops. Native replay and masked command reissue passed, including exact CL647 control actions on normal drops. A setup attempt failed before simulation due to absent per-schedule protocol pointers. Added the pointers and reran.

## Why did precise timing fail?

Post hoc, run both estimators on the same observations from each learned and fixed-gravity tape. Compare their most recent common forecasts issued at least 50 ms before each actual contact, with the most recent exposure in the current flight. The scorer reads native incoming velocities only after prediction. Use the initial plane even though the real paddle moves. Eight of 16 initial encounters were early enough, all from normal views. All 86 later contacts had a match.

For later contacts the learned estimator had lower mean absolute time error, 3.03 vs 6.35 ms. But vertical speed error averaged .085 vs .018 m/s and longitudinal error .047 vs .012 m/s. Every longitudinal error of the new estimator was positive. The forecaster can absorb typical table directions in its displacement offsets. The segment slope also approximates a speed at a discrete interval, with no guarantee of accuracy at contact. These repeated estimates are dependent and cannot assign a causal share of lost flights. Test directional invariance separately from the representation of time and ask if new camera residuals improve later movement.

With the same private simulation profile run `python -m scripts.continual.native_batch optical_exchange 0 1 2 3`, then `python -m scripts.continual.optical_exchange_score` and `python -m scripts.continual.optical_errors`. Primary work, 326.91 CPU seconds. No hardware test.
