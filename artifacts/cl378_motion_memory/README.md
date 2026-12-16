# CL378 · Carrying the recursive response model made both forecasts worse

[Plan](PROTOCOL.md) · [Learner](../../scripts/continual/recursive_encoders.py) · [Evaluation](../../scripts/continual/recursive_encoders_score.py) · [Predictions](results.json.gz)

Fit one regularized displacement model per joint. Each packet updates the previous transition by a rank-one covariance and coefficient change. The nonlinear version includes saturated responses to reference error and interactions with configuration and velocity. 3,805 updates from 15 CL349 center games, excluding every CL377 launch. No ball labels or rewards. Then step forward under the recorded commands of each CL377 branch from the encoder state at recovery. The same action histories are supplied to all comparisons. This is a test of physical prediction conditional on commands. It does not demonstrate live control.

| Mean error (rad) | All 24 branches | 12 shared | Effect of switching preparation | Worst joint per trial | Last displacement (rad/tick) |
|---|---:|---:|---:|---:|---:|
| Last reference | .1275 | .0844 | .1610 | .4089 | .0203 |
| Constant velocity | .8813 | .9725 | .2256 | 1.8664 | .0246 |
| Follower limited to .045 rad/tick | .0413 | .0309 | .0532 | .1261 | .0044 |
| Linear | .1266 | .0971 | .1507 | .3879 | .0160 |
| Nonlinear after one game | .1064 | .0663 | .1518 | .3699 | .0194 |
| After four | .2129 | .2028 | .2942 | .4817 | .0297 |
| After all | .2381 | .2177 | .2980 | .5834 | .0312 |

For each CL317 wrist-only release restore table memory independently. Predict position six ticks ahead given the future executed reference increments. Optional updates use encoders only through the present. Forecast windows overlap. Four releases cover two profiles with changed gravity, ball and paddle mass, drag, damping, gain and delay.

| Wrist error (mrad) | First 12 per release | All | A | B |
|---|---:|---:|---:|---:|
| Follower | 2.890 | 1.236 | 1.155 | 1.318 |
| Frozen table nonlinear | 41.820 | 11.648 | 14.094 | 9.202 |
| Table plus wrist updates | 41.421 | 5.948 | 5.914 | 5.982 |
| Cold wrist updates | 2.518 | .553 | .606 | .501 |

**Stop the recursive regression.** Wrist updates reduced full error compared with frozen, but an empty model was better from the outset. The frozen table model made larger errors as it accumulated experience. No learning claim from the short overlapping windows. An appropriate follow-up is a bounded response that learns directly from displaced positions over the desired horizon and checks for interference. Revisit the local six-cycle correction in [CL112](../cl112_motion_memory/README.md) and the two-axis travel estimate in [CL185](../cl185_loaded_travel/README.md) before investing in another rollout.

Run `python -m scripts.continual.recursive_encoders_score` in CL161 settings. 3.52 process CPU seconds after import. Median and p99 for a single predict-and-update were .090 and .276 ms during fitting. Timing excludes sensing and multistep estimates. The initial run reused CL112 filenames locally. The original files were restored byte-for-byte before committing, the new modules renamed, and the study repeated with matching metrics.
