# CL1216 · The provisional deadline assumed a stationary paddle

[Protocol](PROTOCOL.md) · [Joint readout](../../scripts/continual/moving_start.cjs) · [Trial](../../scripts/continual/moving_start.py) · [Audit](../../scripts/continual/moving_start_score.py) · [Results](results.json) · [Tests](../../tests/test_descent_clock.py)

After [CL1214 lift](../cl1214_first_balance/README.md), correct the provisional time by twice the surface speed multiplied by one plus the optical response ratio and divided by estimated gravity. Start with requested lift and replace it with the centered difference of encoder heights when available at the predicted first impact. The comparison retained the requested speed throughout. Revert to the usual controller at optical confirmation. Release, sensing and command limits unchanged.

| Same 32 releases | Powered first | Second | Both | Pairs | Triples | All hits | Offers with a hit | Median / best run |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| CL1199 guided | 0 | 21 | 0 | 7 | 3 | 35 | 21 | 1 / 5 |
| CL1214 lift | 13 | 15 | 5 | 3 | 2 | 35 | 23 | 1 / 4 |
| Measured | 14 | 14 | 4 | 2 | 2 | 34 | 24 | 1 / 4 |
| Requested | 15 | 13 | 5 | 5 | 3 | 38 | 23 | 1 / 6 |
| Measured, joint learning frozen | 16 | 9 | 4 | 3 | 2 | 33 | 21 | 1 / 4 |

On 29 second contacts with the measured controller, the first correction changed mean absolute error from 43.9 to 34.9 ms on the same trajectories. The first encoder correction gave 35.1 ms. On its own 29 second contacts, requested reduced error from 44.3 to 34.9 ms. On common seconds vs guided, median upward speed fell from 126 to 61 mm/s measured and 36 requested. The correction improved timing but lost lift.

Continued joint learning with measured timing recovered five seconds vs the matching freeze without losing any seconds, but lost pair 119932 and the total gain disappeared after removing the best installation. Requested gained 2, −2, −3 and 6 hits by installation vs guided, with four prior pairs displaced. There is no matched requested freeze. Matched rapid turns vs guided were 2.07 vs 2.30/s for requested and 2.57 vs 2.43 for measured. Jerk per speed was 729 vs 691 and 743 vs 698. Each new condition had one missed start, two powered seconds on four first uses, two runs open at two seconds, no sustained preparation flag and no activation on the four held descents. Reject these timing corrections. Stop pursuing the same unconditional lift.

Independent replay checks each issued correction from earlier pitch encoder readings and both velocity constraints. Python CPU 606.97 s for generation and replay, excluding Node.

```sh
python -m scripts.continual.native_batch moving_start 0 1 2 3
python -m scripts.continual.moving_start_score
```
