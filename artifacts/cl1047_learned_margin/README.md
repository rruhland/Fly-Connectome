# CL1047 · Previous movements helped predict later strokes

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/learned_margin.py) · [Results](results.json)

**Keep this as evidence about learning. The third-contact result failed the motor criterion.** Train on 85 public motion labels from CL1012. Fit one linear readout by accumulating the feature covariance and its product with observed speed. The target uses a visual change of direction and the speed reconstructed from encoders and the first-drop blade lesson. The learner never receives true contacts or response parameters. Test fixed source memory, continuing from the source and learning from zero. All three share the same initial blade identification per history. Only completed drops update memory.

| Speed error in mm/s | Comparable | Continue | Fixed source | From zero | Approach only | Local mechanical model |
|---|---:|---:|---:|---:|---:|---:|
| CL1029 third | 33 | 62.57 | 62.45 | 83.83 | 58.87 | 79.01 |
| CL1006 third | 29 | 55.49 | 57.01 | 78.55 | 61.19 | 52.54 |
| CL1029 later | 73 | 66.34 | 67.41 | 80.36 | 80.02 | 69.88 |
| CL1006 later | 61 | 46.77 | 48.91 | 48.04 | 59.04 | 50.90 |

The continuing model ranked slow and fast third contacts correctly in 92% and 88% of comparisons. On later hits that rose to 89% and 97%. Removing the tool features from the fixed model raised later errors from 67.41 to 81.78 and from 48.91 to 55.27. The source provided most of the improvement on third contacts. Further online updates had limited benefit. Visual labels themselves missed by 39 and 35 mm/s there. The two evaluations share a simulator family with training. Later contacts condition on surviving earlier ones. No changes to movement.

Run `python -m scripts.continual.learned_margin`. 4.42 Python CPU seconds excluding a serialization retry.
