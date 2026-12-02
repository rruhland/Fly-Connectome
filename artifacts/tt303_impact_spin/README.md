# Does incoming spin explain these two missed low openings?

The same arm movements still failed both low shots when we swapped their incoming spin with the spin of a low ball that the arm returned. The successful movement remained legal with either failed shot's spin. For these three contacts, changing the arm movement is a better next bet than adding an absolute spin estimator.

| Fixed incoming flight and unchanged joint commands | Native forward speed after impact | Maximum change in the 3-D departure velocity across the two swaps | Legal under original and both other spins |
| --- | ---: | ---: | ---: |
| 15017, low on the left | 1.10 m/s | 0.089 m/s | 0/3 |
| 9386, low on the right | 2.86 m/s | 0.089 m/s | 0/3 |
| 11071, paid low on the right | 2.69 m/s | 0.043 m/s | 3/3 |

The three original whole-point action tapes reproduced the recorded native contacts, placements and scores. Immediately before the first near contact the physical ball's world angular velocities were (+28, −6, +30), (−35, −3, +30) and (−2, −1, +13) rad/s. Each counterfactual starts with the exact recipient's recorded positions, velocities, actuator references and prior referee events. One native substep before contact we changed only the ball's angular velocity, converting the donor's world vector into the receiving ball's local axes. All contacts occurred on the original native substep. Two variants of the right-side fault needed one or two additional fixed-reference control intervals to settle. The three original spin assignments used unmodified full replay. [All nine native outcomes and prefix digests](outcomes.json) · [Fixed assignment](protocol.json)

This intervention isolates the effect of spin at impact under the simulator's ball and paddle materials. An earlier spin change could affect flight, bounce, approach and what the actor sees. The test says nothing about those effects, the untouched miss on 6043, or the accuracy of the simulator's friction model against a real paddle. No learner received spin, acquired experience, or scored a new return in this diagnostic. [Independent game results](../tt297_frozen_reproduction/README.md) · [Physical-robot comparison of spin observation methods](https://arxiv.org/abs/1905.07967)
