# TT1840–41 · Learning to correct drift between flights

**Four of four fresh releases reached ten consecutive verified flights with the online correction, compared with one of four for the frozen player.** All four corrected runs were still going at the 4.5 s cutoff. Both players made identical first strikes and reached identical first apexes on every release.

| Fresh release | Synthetic profile | Frozen TT1750 | Online correction | Shared depth error, frozen → online |
|---|---|---|---|---|
| 1840121201 | D | 5, rim | 13, capped | 34.2 → 28.7 mm |
| 1840121202 | C | 9, handle | 14, capped | 37.0 → 12.7 mm |
| 1840121203 | D | 5, rim | 13, capped | 42.4 → 28.2 mm |
| 1840121204 | B | 13, capped | 13, capped | 23.8 → 8.4 mm |

The [plan](protocol.json) required a greater number of ten-flight releases and retention of every frozen ten-flight result. Both conditions held. The threshold counts uninterrupted credits from contact one. The terminal impacts that failed to produce a legal flight earned no credit. Capped counts are lower bounds on survival. This small simulation sample tests new releases under previously studied dynamics. It gives no estimate of real hardware performance or long-term stability.

The [TT1790](../tt1790_sustained_transfer/README.md) failures motivated the intervention. We reused its two frozen records and repeated both releases with the new player. C stayed at 14 capped. D improved from five and a rim strike to 12 capped. These two examples are excluded from the four fresh pairs above. The [latest-flight control](../tt1842_latest_flight/README.md) examines the role of retaining corrections across flights.

## What the player learned

The player retains a single signed tilt adjustment within each release. It starts at zero. A reversal in the camera track identifies a possible strike. Once the ball is descending again and the player has at least eight track samples, it projects the landing depth with a ballistic fit. It subtracts the nominal usable face target, including the existing encoder-based displacement estimate. The difference is the prediction error in metres.

The next adjustment retains 90% of the previous tilt and subtracts 16% of the predicted error divided by eight times the desired rise. This denominator approximates the change in landing depth per radian for a small tilt, using twice the launch speed times the flight duration. The correction is limited to ±22 mrad. Each update applies only to subsequent commands. The player discards this memory on reset. There is no training on earlier bounce observations, no cross-release update and no access to simulator contact times, wind, score or true ball position.

Both players use the corrected wrist and external left camera, public robot observations, TT1290 table state, TT1750 optical rebound estimate 0.822 and −0.38 m/s speed floor. The only intervention was the learned tilt. Physics, motor limits, release and camera rig match within each pair.

## Evidence and limitations

For the descriptive depth error, measure the ball's world y offset from the blade center at impact relative to the existing 16.34 mm usable-face target. Compare credits two through the shorter consecutive run and weight each release equally. Mean absolute error fell from 34.33 to 19.51 mm across fresh pairs. Mean absolute rise error against 120 mm on the same contacts changed from 16.52 to 15.68 mm and worsened on two releases. These shared windows exclude failures and extra flights, so survival is the primary outcome.

The [runner](../../scripts/experimental/tt1840_optical_drift.py) independently reissues commands to verify flights, mechanical clearance, motor and force records. The [audit](../../scripts/experimental/tt1841_drift_audit.py) regenerates every command from the public observation packets and checks identical observations through the first differing command and identical release, impact and first apex. The [results](summary.json) include every update, endpoint, signed impact offset, consecutive rise and receipt hash.

## Reproduction

From the repository root with the saved protocols and CPU 3 available, run

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1840_optical_drift run 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1841_drift_audit
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1842_latest_flight run 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1843_latest_audit
taskset -c 3 .venv/bin/python -m pytest -q tests/test_tt1840_optical_drift.py
```
