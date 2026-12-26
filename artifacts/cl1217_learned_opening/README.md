# CL1217 · Does carrying the previous rebound improve the next movement?

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/learned_opening.cjs) · [Trial](../../scripts/continual/learned_opening.py) · [Audit](../../scripts/continual/learned_opening_score.py) · [Results](results.json) · [Tests](../../tests/test_descent_clock.py)

**Continued joint learning helped within the new controller. The previous rebound alone was unreliable for choosing an opening.** Use the last observed optical response to estimate how much lift would be needed to restore the nominal passive launch. Cap the request at the learned first effort. When no shortfall is expected the controller keeps preparing for the second stroke. No estimate is supplied for a new installation. This uses the [CL1214](../cl1214_first_balance/README.md) paired readout with the original timing. The control with opposite dependence uses the same movement equation with the sign of the difference reversed.

| Four simulated setups, 32 drops | Adjusted drops | First | Second | Both | Pairs | Triples | Hits | Offers with a hit | Median / best run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| CL1199 guided | 0 | 0 | 21 | 0 | 7 | 3 | 35 | 21 | 1 / 5 |
| Carry | 14 | 6 | 18 | 2 | 7 | 1 | 37 | 22 | 1 / 4 |
| Carry, joint fit frozen after setup | 14 | 5 | 17 | 2 | 4 | 1 | 30 | 21 | 1 / 4 |
| Opposite | 13 | 4 | 16 | 2 | 6 | 4 | 37 | 18 | 1 / 6 |

- Compared with its matching freeze, carry gained 0, 4, 1 and 2 hits across installations. No previous powered second, pair or triple was displaced. Five offers improved in total hits, none worsened. Matched rapid turns 2.04/s for both and jerk per speed 702 vs 713. Both controllers still update grip and rebound memory. Only joint updates are isolated.
- Compared to guided, rapid turns fell from 2.49 to 1.95/s and jerk per speed stayed 698. Carry gained two hits on the weakest eight drops and three on the next eight, losing three across higher responses. One gain was a pair on 119930. After .60 estimated response, 119912 switched to .79 in simulation. The opening was powered but the second was lost, displacing a pair and a triple. Two other prior seconds and another triple also fell away. The net advantage vanished without the best installation. Four first offers unchanged, two powered seconds. Six hits on eight grip changes vs five guided.
- Each condition missed one start and had no active holds or sustained preparation flags. Two carry runs open at two seconds, four opposite. The opposite rule tied on total hits. Keep the joint learning result, reject replacing the player. Require fresh testing under unpredictable changes before claiming transfer.

Run the following in the CL1199 environment. Verification reconstructs 31 adjusted exchanges for carry, 31 frozen and 30 opposite. Python CPU 640.12 s including audit, excluding Node.

```sh
python -m scripts.continual.native_batch learned_opening 0 1 2 3
python -m scripts.continual.learned_opening_score
```
