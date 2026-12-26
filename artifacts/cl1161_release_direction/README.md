# CL1161 · Remember how often the next drop continues in the same direction

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/release_direction.py) · [Audit](../../scripts/continual/release_direction_score.py) · [Results](results.json) · [Tests](../../tests/test_drop_switch.py)

Every player uses the same wide pose, grip inference and continually updating motor. Only the expected lateral velocity used before the next drop changes. Wide assumes zero. Mean uses every visible incoming estimate. Latest uses the most recent measurement. Direction keeps the last observed sign, typical absolute speed and counts of repeated vs reversed signs. A uniform prior gives each transition one initial count. Multiply speed and last sign by twice the estimated repeat probability minus one. The first observation learns speed and sign. The next gives evidence of persistence. Missing values and zero leave the direction estimate unchanged.

Replayed [CL1157](../cl1157_pose_budget/README.md) and [CL1159](../cl1159_drop_switch/README.md) with both new learners. Verified every first trace against wide, then reconstructed the estimates and checked all movement histories. Reused both controls. No knowledge of the change schedule. Exposures and action limits unchanged.

| 32 drops per row | Predictor | Next velocity MAE | Powered second | Pairs | Through fourth | Powered hits | Best | Flags / 36 | Open at 2 s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Consistent bias | Wide | 3.02 | 27 | 6 | 2 | 37 | 4 | 9 | 4 |
| | Mean | 1.28 | 28 | 6 | 3 | 40 | 4 | 8 | 3 |
| | Latest | 1.64 | 28 | 8 | 3 | 43 | 5 | 9 | 3 |
| | Direction | 1.94 | 27 | 6 | 3 | 39 | 5 | 9 | 3 |
| Reversals | Wide | 3.43 | 29 | 5 | 3 | 42 | 4 | 10 | 3 |
| | Mean | 3.90 | 25 | 5 | 2 | 35 | 4 | 7 | 1 |
| | Latest | 3.61 | 27 | 8 | 2 | 38 | 4 | 7 | 1 |
| | Direction | 3.36 | 29 | 6 | 2 | 39 | 4 | 11 | 3 |

Velocity error uses common optical lessons on wide in held ball radii per second, 24 later observations with consistent bias and 27 with reversals. Starts were 29 and 32 respectively. All players had median one and all held controls stayed inactive.

**Where direction helped.** On reversals it gained exactly one hit per setup over the mean, keeping every powered second and pair. It lost the run through contact four on 115921. It also lost three hits to wide, including a run through fourth on 115922. At the first reversal and one drop later the four setups together produced 5 then 3 hits for direction, 2 then 3 for mean, 3 then 3 for latest, and 7 then 3 for wide. On restoration and one later these were 6 then 5, 6 then 6, 5 then 7, and 6 then 7. The strongest recovery against the mean came on the first switch before any evidence about its new sign. A smaller commitment helped there.

**What latest changed.** It produced eight pairs on each panel. With consistent bias it retained every second, pair and triple of the mean, but lost a pair and triple on 114805 vs wide. Rapid turns on matched sequences rose from 2.26/s for mean to 2.99/s for latest. With reversals they fell from 2.22 to 1.77/s but latest displaced the second on 115934. Peak 100 ms preparation travel on consistent setups was 5.27 mm for latest and 5.24 for direction vs 4.74 for wide. No candidate passed. Keep wide as a control and distinguish repeatable post-contact drift from the unpredictable release.

Run `python -m scripts.continual.native_batch release_direction 0 1 2 3`, repeat for slots 4 5 6 7, then `python -m scripts.continual.release_direction_score`. Generation 712.97 and replay 200.70 Python CPU seconds.
