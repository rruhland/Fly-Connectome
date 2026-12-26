# CL1241 · Bringing the user's arm history into simulated play

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/personal_start.py) · [Independent reconstruction](../../scripts/continual/personal_start_score.py) · [Results](results.json)

**The median run increased from one powered hit to two in these simulations.** Transferring the mean response while resetting uncertainty kept all the previous second, third and fourth successes of [CL1238 reference](../cl1238_compact_transfer/README.md). Gains in total powered hits disappeared outside the best room. Best run stayed three. Keep experimental.

The pitch model started with CL952 table experience, then learned from 382 updates across all 18 archived Desk 65 activations. A dense solve checked that initial state. In simulation restore the broad table covariance for the mean-only transfer to let subsequent measurements change the estimate more easily. Check all online fits independently. The setup still uses a simulated operator following camera framing advice and a calibration movement. The optical action blend includes prior bouncing practice. The first impact is passive. Count a powered hit on upward speed over 50 mm/s and rise of at least 45 mm.

| Initial state and learning | Powered second / 32 | Through third | Through fourth | Total powered | Median run |
|---|---:|---:|---:|---:|---:|
| Table response, updating | 29 | 14 | 1 | 46 | 1 |
| Personal mean, updating | 29 | 17 | 2 | 48 | 2 |
| Personal mean and covariance, updating | 29 | 15 | 2 | 47 | 1 |
| Personal mean, freeze after setup | 24 | 13 | 2 | 43 | 1 |

The mean-only player added pairs on 123802, 123804 and 123816. It powered the fourth on 123804 and 123815 with 51 and 42 encoder counts of average pitch command travel between touches. It lost a later hit on 123822. Matched rapid turns were 2.71 vs 2.66/s for the table reference, jerk per speed 674 vs 676/s². Both got four active seconds and two pairs on first releases. On the last two offers per room after restoration, pairs were six vs five. One missed activation each, no held starts or sustained preparation flags.

Continuing to learn compared with freezing after initial setup gained five seconds and four pairs, keeping all previous seconds and pairs. It replaced a powered fourth on 123833 with one on 123815. Matched rapid turns were 2.74 vs 3.20/s and jerk per speed 676 vs 719/s². The net pair gain survived excluding the best room against both the reference and freezing. The total hit gain did not.

The simulation itself uses a fit from attempts 41–50 and an oscillation from 56. See [CL1242](../cl1242_separate_start/README.md) for the comparison without those records in the learner. No hardware change or table qualification.

Run `python -m scripts.continual.native_batch personal_start 0 1 2 3` then `python -m scripts.continual.personal_start_score`. Generation 517.94 and verification 138.36 Python CPU seconds excluding Node and an initial verifier import failure.
