# CL447 · Outgoing ball history could not supply CL443's three choices

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/public_posture.py) · [Results](results.json) · [Teacher](../cl443_branch_posture/README.md)

The teacher retained all six ordinary wins and recovered all six selected low returns. Can a camera readout choose positive pan, elbow family and roll side in time? Exclude every trajectory with the same launch across both players. Use the latest public six-component ball sample at receipt and the latest at each subsequent decision, while the first inward packet has not yet appeared. Choose each bit by inverse-distance votes among eight neighboring training demonstrations at the same elapsed time. A second policy freezes the initial choice and a third ignores pixels, taking the available label majorities at each tick. Training coverage is limited to the 70 observed successful continuations and six rescued low failures in CL376. This is a biased, extremely imbalanced sample.

| Choice | All bits right on ordinary, first / last | Low, first / last | Final reference within .05 rad on selected ordinary / low |
|---|---:|---:|---:|
| Updated each tick | 40 / 36 of 70 | 0 / 0 of 6 | 6 / 0 |
| Frozen at receipt | 40 / 40 | 0 / 0 | 6 / 0 |
| Elapsed time alone | 38 / 10 | 0 / 0 | 6 / 0 |

Reference error compares to the successful CL443 choice at five ticks before impact using privileged movement from first inward observation. All six ordinary references converged, which is insufficient evidence of success given the failure of nominally reachable movements in CL377. The closest low error for dynamic was .08 rad, the worst 1.23. **Stop before native intervention.** No proof the three-bit strategy can work from ball history, no test of richer opponent cues, and no live improvement. The original camera histories may also change after the arm moves differently. A future pilot should compare more balanced demonstrations and actual opponent motion.

Run `python -m scripts.continual.public_posture`. Primary, 2.01 CPU seconds.
