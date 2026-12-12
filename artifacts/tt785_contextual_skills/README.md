# Can a learned choice protect the original movement?

**Stop.** The prior favoring the original movement selected it on every shot in the second block. Removing that preference gained three in the second block but gave up an earlier win. The balanced alternative changed 65 of 97 movements on the later inputs.

The five available skills are the original rolling movement, half speed on the first two commands, the expanded demonstration bank, an equal blend, and a bank expanded with rescues only. Use the matched rehearsal outcomes from [TT780](../tt780_onset_transfer/README.md) and [TT781](../tt781_induced_flights/README.md), excluding the supplied future observation and methods trained on TT778. Every group is predicted before its original game contributes any teaching signals. Only the ordinary lagged approaches were graded. The earlier decision to condition assessment on ordinary mode can use a later sighting. These data cannot verify deploying the selector at onset.

| Update | First TT754 / 116 | First TT775 / 97 | Revisit TT754 / 116 |
|---|---:|---:|---:|
| Original | 110 | 82 | 110 |
| Prior favoring original | 110 | 82 | 110 |
| Reset before TT775 | 110 | 80 | 108 |
| Legal only | 110 | 82 | 110 |
| Balanced prior | 110 | 85 | 109 |
| Shuffle within game | 110 | 82 | 109 |
| Lock after TT754 | 110 | 82 | 110 |

Pay one for a legal nominal return plus up to 0.15 for depth minus absolute width. Because all five scores are available during practice, normalize the exponentially weighted probabilities separately within each context. Choose temperature by bisection so the average relative entropy from the chosen categorical prior stays below 0.10 nats. Fit probabilities by ridge regression from the public onset reading, projected width, lag and measured joint changes. Use the largest predicted score directly.

The distribution constraint is inspired by Kupcsik et al., *Model-based contextual policy search for data-efficient generalization of robot skills* (2017), and [Bolero's contextual REPS implementation](https://github.com/rock-learning/bolero/blob/master/bolero/optimizer/creps.py). This implementation uses full practice comparisons and a discrete policy. It does not require a fitted context reward baseline or backpropagation.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt785_contextual_skills.py). The comparison cost 1.31 CPU seconds, with no new simulations. Run `python -m scripts.experimental.tt785_contextual_skills run`.
