# CL597 · Condition direct rates on predicted shortfall

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/conditioned_reach.py) · [Verifier](../../scripts/continual/conditioned_reach_score.py) · [Evidence](results.json) · [Tests](../../tests/test_drift_echo.py)

Inspired by the trajectory conditioning paper and code linked in the protocol. Predict signed shortfall using local affine regression on disjoint practice. Use the empirical covariance of 32 aligned command sequences to distribute a correction across joint rates after the first four commands. Reuse historical prefixes and recovery. This compares individual decisions in native physics and cannot measure live streaks.

| Method | Contacts | Legal | Legal at all three heights |
|---|---:|---:|---:|
| Original rolling | 168 | 140 | 125 |
| Conditioned | 170 | 138 | 122 |
| Isotropic | 169 | 138 | 124 |
| Reversed | 161 | 130 | 116 |
| Shuffled | 166 | 133 | 116 |

The first roster fell from 98 to 93 legal with two saves and seven displaced wins. The second rose from 42 to 45 with five saves and two losses, including opening 6596. Neither additional contact became a legal shot. The number of three-height wins fell on each roster.

Use CL524 settings and run `python -m scripts.continual.native_batch conditioned_reach 0 1 2 3`, then `python -m scripts.continual.conditioned_reach_score`. Primary implemented and verified this study. Reported CPU seconds were 149.0.
