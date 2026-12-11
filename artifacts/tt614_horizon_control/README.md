# How much does the choice of forecast credit matter?

The [TT613](../tt613_online_forecast/README.md) learner earned 146 returns with median 3. Shifting credit by two forecast horizons earned 113 with median 2.5. Both failed immediately five times. Normal credit improved nine streaks, shortened seven and tied eight. All opening fingerprints matched. The first credit and all preceding commands were identical.

This exploratory control was specified after seeing the second historical result. It preserves the joint, the binary reward and the magnitude of a given update before clipping. It changes subsequent actions and therefore later training data. Both policies exceeded the fixed average's 79 total here. The difference between update rules is weak evidence for the specific credit assignment. Neither performance on these previously played starts nor a single permutation establishes a causal learning benefit.

[Protocol](protocol.json) · [Results](summary.json) · [Control](../../scripts/experimental/tt614_horizon_control.py) · [Audit](../../scripts/experimental/tt614_report.py)

```bash
python -m scripts.experimental.tt614_horizon_control run
python -m scripts.experimental.tt614_report
```
