# CL435 · Joint feedback timing matters

[Plan](PROTOCOL.md) · [Interface](../../scripts/continual/drop_bus.py) · [Scoring](../../scripts/continual/response_drop_score.py)

Three seconds in each CL434 setup. Counts are consecutive qualifying flights, stars indicate time limits. The last row gives maximum 50 ms speeds over all five joints in degrees/s for each online arm. Clearances passed.

| Arm | Regular center | Regular changed left | Irregular center | Irregular changed left |
|---|---:|---:|---:|---:|
| Table + updates | 9* | 8* | 9* | 4 |
| Frozen table | 9* | 7 | 8* | 4 |
| Cold + updates | 3 | 3 | 5 | 4 |
| Table + updates peak | 18.4 | 56.9 | 39.3 | 67.5 |

Send accumulated positions and sample encoders every two ticks or at intervals 2,2,3,2,1. Hold feedback in between. Round to 4096 steps/turn. The first write rounds the initial reference even before ball observation. The inverse model learns from its intended rates and the held measurements, while the actuator sees discrete target changes. The camera still has accurate capture-time registration. Different exposure, feedback and command timing, load uncertainty and a real mount remain untested. A limit on intended motion does not constrain actual peak speed.

A small online gain of two flights across four matched cases warrants independent tests. These are only two known releases. CL438 tests an alternative to holding the last sample. With CL432 settings run `python -m scripts.continual.native_batch drop_bus 0 1`, follow with slots 2–7. Primary, 232.99 CPU seconds.
