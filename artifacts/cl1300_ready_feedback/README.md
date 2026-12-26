# CL1300 · Standalone short-flight feedback replay

[Download ZIP](ready-feedback.zip) · [Start here](START.md) · [Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/ready_feedback.py) · [Validation](../../scripts/continual/ready_feedback_score.py) · [Tests](../../tests/test_ready_feedback.py) · [Results](results.json)

The offline reader runs with Python's standard library and a 2.6 kB model. Two simulated numeric Ready v3 examples are included. It reads side ball and paddle detections, wrist availability, encoder angles and recorded joint references. It forecasts the next bounce from the table-tennis acceleration model, predicts three short-flight pitch increments, and carries optical experience from earlier drops. No simulator, calibration motion, Node, network, camera, device interface or third-party package is needed. A local file's activation time is supplied. This is only one part of [CL1296](../cl1296_sliding_switch/README.md). It cannot detect a release, supply the general controller when the expert defers, or establish what would happen after a different action.

### How close is the port?

Convert the 32 CL1296 online drops to the relevant numeric fields. Reconstruct the resting survey from the first five available pre-activation blade marks. Store frame centers separately, following [the hardware branch](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/practice.py). Use the delivered wrist stamp for the synthetic processing timestamp. Test the CL1296 mean matrix in every condition. One inactive drop stays inactive. All 31 activations have forecasts and 30 have optical lessons. The reader uses a local linear approximation of encoder lift to learn these lessons. Timing difference compares forecasts, while impact error compares against 28 available simulated second contacts.

| Supplied and estimated quantities | Forecast difference, ms | Matched pitch receipts / 143 | Impact error, ms |
|---|---:|---:|---:|
| Original optical prior and delay | <.001 | 143 | 28.97 |
| Only original delay, learn optical prior | .04 | 143 | 28.98 |
| Only original optical prior, 40 ms | 7.39 | 105 | 24.70 |
| Learn optical prior, 40 ms | 9.08 | 99 | 24.47 |
| Fixed .55 and 40 ms | 35.90 | 104 | 41.05 |

Count all three pitch joints together at ticks where the original short expert had full weight. The scorer applies the original absolute limits to proposals for comparison. On the matched run, 21 required clipping. The reader reports relative proposals before clipping. Each tick uses recorded references, never the previous predicted command. The installation's startup estimate of clock age itself becomes stale when the camera changes. A closer match to the old controller can leave a larger physical timing error.

On [CL1295](../cl1295_sliding_skill/README.md), using this common matrix instead of its separate room splits matches 136/208 even with the old ratios and timing. Starting cold at .55 with 40 ms and updating yields 127/208, vs 82/208 fixed. Mean absolute timing error against 30 simulated second contacts is 17.06 ms learning vs 25.49 ms fixed. Different room conditions and actions preclude direct comparisons of success. Natural user records were unavailable and the public optical CSV lacks raw centers, joint exchanges and wrist availability times needed by this reader. No claim of real performance.

Run `python -m scripts.continual.ready_feedback_score` then `python -m scripts.continual.ready_feedback_bundle`. Scoring CPU 4.99 s. See [CL1301](../cl1301_ready_lag/README.md) before interpreting time offsets.
