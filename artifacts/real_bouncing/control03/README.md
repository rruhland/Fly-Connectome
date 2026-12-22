# Control 03 · Exposure timestamps

Run `python -m scripts.bouncing.timed_score nominal`, then replace nominal
by load and lag. Use the [Control 01 environment](../control01/README.md).
The nominal run reuses Control 02 arc and 30 Hz baselines.

The original wrapper treats sparse observations as expired. In
[the initial attempt](initial_expiry.json) the first delivery was also the
last one consumed. Each delay scored 14 through passive rebounds. The revised
exchange preserves the earlier encoder read and alternating command schedule.
With 50 ms sample intervals and up to 83 ms nominal delay, optical expiry
uses the actual last exposure and 150 ms maximum age. An expired run cannot
resume. The optical estimator estimates acceleration using a curvature
contrast with an Earth gravity prior. Each input position enters once.

| Panel | 30 Hz | Arc 50 ms | Timed 50 ms | Arc 83 ms | Timed 83 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Development](nominal.json) | 65 | 52 | 43 | 27 | 41 |
| [Load](load.json) | 61 | 45 | 35 | 21 | 33 |
| [Lag](lag.json) | 48 | 49 | 41 | 21 | 22 |

At 50 ms timed loses 9, 10 and 8 flights. On replication its four load
deltas against arc are −2, 0, −2, −6 and lag deltas are −1, −4, −1, −2.
At 83 ms it gains 14, 12 and 1, including losses on 7302 and 7401. Both
20 Hz timed treatments retain half the respective baseline except lag
at 83 ms. Note the original 30 Hz failure on 7401 (only 2 flights).
Actual-time fitting is useful with greater image age but no universal
winner emerged. No automatic selection from these data. Synchronous RGB
and fresh capture-time encoders remain substantial simplifications.
