# CL1032 · Two cameras reveal a relative delay, with an important ambiguity

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/clock_mix.py) · [Results](results.json)

**With a stable wrist, combining the arm's prior with the object estimate cut mean error from 7.59 to 4.30 ms. Making the wrist stream 12 ms later raised it to 11.50 ms.** This makes the single-clock assumption unsafe to generalize.

Use [CL1031](../cl1031_fall_sync/README.md) at its deadline. Compare the probability of an unchanged camera with that of a broad timing change. For small disagreements use mostly the prior arm measurement. Large disagreements shift weight onto the current ball estimate. Fixed assumptions in the protocol. Also test equal averaging. All actions remain those of the recorded policies.

| Mean absolute error, ms | N | Arm | Ball | Equal | Mixture |
|---|---:|---:|---:|---:|---:|
| CL1029 later | 44 | 7.59 | 5.67 | 5.66 | 4.30 |
| After change | 12 | 16.42 | 3.99 | 8.50 | 4.91 |
| Same timing | 32 | 4.28 | 6.30 | 4.60 | 4.06 |
| CL1025 constant | 44 | 3.02 | 4.21 | 2.98 | 3.02 |
| CL1029 with extra wrist delay | 44 | 7.59 | 14.84 | 8.99 | 11.50 |
| CL1025 with extra wrist delay | 44 | 3.02 | 13.40 | 6.28 | 8.25 |

Both combinations passed the original checks. On CL1025, simply keeping the startup calibration scored 2.00 ms. Stress uses a queue of previously delivered wrist marks with later timestamps, preserving processing delay, without new frames. In both archives exposure ages started equal. A change in the wrist delay masquerades as an opposite change in the side camera. Arm history can also be stale. A third independent observation is needed to attribute the disagreement reliably. No permission change or play benefit established.

Run `python -m scripts.continual.clock_mix`. .91 Python CPU seconds.
