# Can earlier body experience make movement value easier to learn?

**Stop.** A five-control body representation ranked the legal movement above the fault in 59.2% of comparisons within mixed arrivals. It selected only 32/55 nominally legal movements, six gains and nine losses against the original mean. The shuffled control reached 29/55 with 55.7% ordering. The earlier [direct action features](../tt624_demonstration_value/README.md) selected 40/55.

We used 10,980 public windows from the earlier TT476 demonstrations to fit a direct affine mapping from five commanded increments, current encoders, reference lag and previous measured motion to displacement and last measured increment. A second regression learned the concurrent change in visible ball position and velocity. These fits took 2.6 CPU seconds. The [camera-calibrated body map](../tt395_relative_policy/README.md) expressed the estimates as relative paddle and ball position, orientation, velocity, normal approach and impulse descriptors. This freezes the representation before fitting any nominal reward labels. TT624 groups, folds, tree settings, alternatives and supervision stayed fixed.

The target labels grade the full nominal continuation. These features describe the first five controls, during which some shots do not yet reach the paddle. No new physical games were used. This does not rule out learning a transferable body model over a different time horizon. The current representation did not justify testing more variants on this sample.

[Protocol](protocol.json) · [Results](summary.json) · [Body learning](../../scripts/experimental/tt625_body_embedding.py) · [Comparison](../../scripts/experimental/tt625_report.py)

```bash
python -m scripts.experimental.tt625_body_embedding
python -m scripts.experimental.tt625_report
```
