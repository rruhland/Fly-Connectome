# CL1176 · Does the paddle stay quiet?

[Protocol](PROTOCOL.md) · [Analysis and replay](../../scripts/continual/sustained_motion.py) · [Results](results.json) · [Tests](../../tests/test_sustained_motion.py)

**The longer forecast detected renewed motion but often never indicated quiet.** This test replays existing simulations with fixed commands during a 500 ms preparation interval. It changes no arm action or release time. Previous optical observations of the paddle inform the flex model, together with startup response, public joint readings and earlier commands. Lock the decision before examining CL1175 scores. Only grading uses simulated paddle truth.

At each of seven reads spaced 1/30 s apart, forecast the worst of seven overlapping 100 ms windows spanning the next 300 ms. Use a vertical travel and speed margin as specified in the protocol. Score a violation if 3D paddle travel exceeds 1 mm or peak speed exceeds 50 mm/s in any window from indication through release. Include the four held offers. Count no indication by 200 ms as a timeout at full delay.

| CL1175 wide, 36 preparations | Mean extra ms | At indication | Later only | Timeout | All problems | Mean absolute forecast error |
|---|---:|---:|---:|---:|---:|---:|
| 300 ms, online | 62 | 1 | 0 | 9 | 10 | .247 |
| 100 ms, online | 21 | 1 | 5 | 0 | 6 | .296 |
| 300 ms, startup only | 44 | 2 | 2 | 6 | 10 | .246 |

The error target is the same 300 ms maximum for each method. The 300 ms online model indicated quiet too soon on 117501. Drawing its delays independently of the preparation would leave 5.5 violations on average. Fixed waits of zero through six ticks left 7, 7, 6, 5, 5, 4 and 2 violations. On CL1170 grip two ticks cleared every flag while the online rule had three problems. CL1170 wide started clean. On CL1056 the online rule had five problems in 44 preparations. No timing rule qualified. Paddle motion alone cannot establish hand clearance.

Run `python -m scripts.continual.sustained_motion` on the archived traces. Replay 13.01 CPU seconds.
