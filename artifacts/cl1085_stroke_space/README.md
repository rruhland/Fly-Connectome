# CL1085 · A useful strike is sometimes available after the cue

[Protocol](PROTOCOL.md) · [Reconstruction](../../scripts/continual/stroke_space.py) · [Joint replay](../../scripts/continual/stroke_space.cjs) · [Results](results.json)

At the first authorized readout in each [CL1082 local](../cl1082_short_desk/README.md) session, fork the entire physical prefix into 13 bounded movements. Preserve the actuator queue, flex, ball and any prior collision. All original measurements and collision histories reproduced exactly. The diagnostic stops using camera feedback after the fork. Its movements and the evaluator's choice of outcomes are unavailable to the learner.

| Rebound setting | Starts of 8 | Median time to original second impact | Player active seconds | Any active second | Active second followed by contact |
|---|---:|---:|---:|---:|---:|
| .45 | 5 | 165 ms | 0 | 0 | 0 |
| .53 | 8 | 196 ms | 0 | 0 | 0 |
| .61 | 6 | 200 ms | 1 | 4 | 4 |
| .69 | 7 | 248 ms | 7 | 7 | 7 |

The arm needed over 50 mm/s upward and at least 45 mm of rise. At .53 the best rise in 104 trials was 42.61 mm. At .61 even the same smoothed reversal succeeded four times and retained the next touch. Immediate lift across all conditions gave six active seconds. A single lowering exchange before lifting gave eleven, ten with another collision. A subsequent touch can be passive. The last column requires a single movement to achieve both outcomes.

Keep .53 in the test. Changing coordination or preparing earlier could still improve on this narrow family. No held interventions or motion-quality claim. Six missed starts are unchanged. These are repeated mechanical probes of the same releases.

Run `python -m scripts.continual.stroke_space` from the repository root with the CL1082 environment. 76.22 CPU seconds including Node for the successful run.
