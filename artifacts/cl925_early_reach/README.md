# CL925 · How much does the starting pose constrain the shot?

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/early_reach.py) · [Results](results.json) · [Tests](../../tests/test_reverse_reach.py)

An independent reviewer suggested that the practice teacher's forward boundary might exclude useful contacts. The historical reach witnesses came from a different setup. This test used only the current learned body, public forecasts and joint references to fit each candidate.

| Contact window in control cycles | Feasible on 38 faults | Feasible on 28 wins |
|---|---:|---:|
| ±6 with forward penalty | 1 | 11 |
| −12 to +6 without forward penalty | 2 | 11 |
| Wider with freely chosen starting joints | 30 | 22 |

An earlier contact by itself supplied zero new feasible faults outside the old range. Free preparation added 28. On those 28 best feasible fits, the required travel exceeded the available travel by over .05 rad in pan on 26, shoulder on 18, elbow on 20, wrist flexion on six and roll on 25. Multiple axes can exceed the budget. These choices minimize model error, so shorter alternative paths may exist.

Each fit includes a vectorized table clearance penalty and a modeled outgoing speed target. Free preparation removes approach travel and optimizes the pre-strike joint angles while maintaining the same stroke speed cap. See the protocol for tolerances. The narrow search misses 17 actual wins. The model is a limited diagnostic and its counts cannot establish reachability or a score. [CL926](../cl926_preparation_time/README.md) tests travel from observed earlier postures.

Run `python -m scripts.continual.early_reach`. Recorded CPU 15.57 s.
