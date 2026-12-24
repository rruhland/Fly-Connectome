# CL776 · A timing shift alone falls short on most of the rescued pairs

[Protocol](PROTOCOL.md) · [Reconstruction](../../scripts/continual/strike_margin.py) · [Measurements](results.json)

**Only two of five rescued pairs had the full equivalent speed within 50 ms of the actual strike.** Each had its best upward speed after the real simulated hit. Two also reached the target in an optimistic linear estimate of what different joint movements could do within 1° of the original pitch. That estimate reached all five if unconstrained in pitch. Changing angle may redirect the ball and cost later contacts.

| Second impact, medians | All 16 | Five pair saves |
|---|---:|---:|
| Available lead from opening, ms | 268 | 232 |
| Local speed / target, mm/s | 174 / 320 | 105 / 236 |
| Peak in ±50 ms, mm/s | 221 | 217 |
| Time of peak relative to hit, ms | +20 | +42 |
| Estimated ceiling, same pitch ±1° / free, mm/s | 304 / 336 | 218 / 333 |
| Reaching target by timing / bounded pitch / free pitch | 2 / 7 / 13 | 2 / 2 / 5 |

Reconstruct every [CL775](../cl775_launch_energy/README.md) original trajectory and the local velocity of the blade point where contact occurred. Divide the paired added vertical speed by 1.70 times the upward normal component. This gives a median additional request of 140 mm/s. Each row is a separate median. Permit the material point to move under the original issued references and compare its velocity across nearby times. The ball would usually miss this point if just the timing changed. The alternative [CL737](../cl737_crossing_room/README.md) estimate uses the actual actuator order, linearized response, reference at the first provisional opening and true contact time. It preserves the perturbation through an offset at the original trajectory. No guarantee of unchanged contact time or reachable speed in the nonlinear plant follows.

After adding vertical launch energy at the same collision, median first change to the observations was 76 ms, to issued commands 122 ms and to measured motion 155 ms later. Part of the gain can therefore involve later revisions. This is an offline sensitivity analysis on an outcome-selected subset. No changes to the motor. See [CL778](../cl778_assisted_opening/README.md) for the next test.

Use the CL775 environment. About 2.56 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.strike_margin
python -m pytest -q tests/test_launch_energy.py
```
