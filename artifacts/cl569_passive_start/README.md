# CL569 · What the arm controls after an identical first bounce

[Protocol](PROTOCOL.md) · [Alignment amendment](ALIGNMENT.md) · [Observation control](../../scripts/continual/passive_start.py) · [Matched hold](../../scripts/continual/aligned_hold.py) · [Verifier](../../scripts/continual/passive_start_score.py) · [Evidence](results.json)

**Acquired table joint control helped sustain later flights even when the first collision was identical.** In four familiar CL560 simulation starts, hide the ball from the motor until a measured downward velocity below −.6 m/s is followed by upward velocity above .6 m/s. The regular camera watchdog continues to run. This experimental mask never provides a contact timestamp, target or movement. The delayed controllers share all initial optical calibration and learned object and arm maps. Both update their joint inverses. Only previous joint practice differs.

| Consecutive qualifying flights in six seconds | High − | High + | Shifted − | Shifted + | Total | After excluding first flight |
|---|---:|---:|---:|---:|---:|---:|
| Delayed, practiced | 9 | 15 | 13 | 16 | 53 | 49 |
| Delayed, empty inverse | 4 | 6 | 5 | 7 | 22 | 18 |
| Matched stationary | 3 | 2 | 2 | 3 | 10 | 6 |
| CL560 ordinary, practiced | 7 | 14 | 18 | 13 | 52 | 48 |
| CL560 ordinary, empty inverse | 6 | 7 | 7 | 5 | 25 | 21 |

On every delayed run the first contact matched the aligned stationary event exactly at 225 or 212.5 ms. The first qualifying optical reversal arrived at tick 20. The first different command was at tick 24, 400 ms after release. Subtracting one flight is a descriptive adjustment. The first ascent can still be in progress when control starts. The first collision and the prefix of commands and observations are the causal checks.

Joint practice gained 14 on high and 17 on shifted, still +22 after excluding its best release. The cost of waiting was inconsistent. Ordinary gained five on shifted negative and lost two, one and three on the others. Delayed practiced reached both positive-roll time limits. Both negative rolls ended on rim or underside after 3.07 and 5.32 s. Longer survival and more completed flights can differ. The empty inverse survived 4.08 and 5.37 s on those same cases.

**Use matched starting encoders for new stationary controls.** Ordinary CL560 hold leaves the initial continuous reference alone. The active path first snaps the starting reference to the encoder grid, up to .267 counts on these starts. Even this small change altered the detailed first-contact event in every comparison to old hold. The aligned reference preserved all four stationary flight counts and all CL560, CL567 and CL568 timing decisions. Two encoder counts of separation remain an instrumentation check. Movement before first contact alone does not establish transfer or a safety margin.

The masked observation test cannot demonstrate that online updates were necessary. The table-trained inverse was already useful before adaptation. Fixed roll, starting posture, the crossing estimate and designed speed maintenance remain. These are two releases with opposite rolls in each, no new physical evidence. Do not deploy the mask or interpret waiting as a validated safety strategy.

With CL524 settings run `python -m scripts.continual.native_batch passive_start 0 1 2 3`, repeat with `aligned_hold` then run `python -m scripts.continual.passive_start_score`. Twelve new native records, reissued with masked encoder inputs, checked action and observation prefixes, events and prior timing comparisons. Primary, 278.41 CPU seconds including verification.
