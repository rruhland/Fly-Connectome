# CL1364 · One ordinary drop distinguishes two stable simulated shoulders

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/travel_memory.py) · [Experiment](../../scripts/continual/travel_memory_score.py) · [Results](results.json)

Replay the CL1358 base and CL1362 unprojected commands from four short development rooms, eight drops each. Retain the settling disturbance and add the change due to an alternative shoulder response before encoder rounding. The unmodified case reproduces the logged readings. A simulated shoulder can delay travel beyond the [recorded 16-count range](../cl1360_command_overlap/README.md) over three commands. That range is an experimental hypothesis. Hardware can behave differently.

Compare two ten-tap recursive least squares predictors on public command and encoder counts. Each scores the next reading before updating. The predictors differ in how they transform the input at large travel. Halve their relative loss after clipping at ten between offers and double covariance. Compare with reset to post-warmup weights, preserving recent commands. No ball, score or plant label enters this learner.

| History | At release / 62 | Six writes later / 62 | Estimated second contact / 62 | End / 64 |
|---|---:|---:|---:|---:|
| Normal, carry vs reset | 54 / 0 | 57 / 26 | 60 / 37 | 64 / 58 |
| Limited, carry vs reset | 54 / 0 | 60 / 51 | 60 / 49 | 63 / 58 |
| Switch twice, carry vs reset | 27 / 0 | 32 / 35 | 35 / 38 | 47 / 61 |

Counts require a strict preference for the correct model. Warmup leaves both tied, as does every reset at release. All eight second releases favor the correct extreme in both stable conditions. Two offers never activate. Contact time uses the opening public estimate rounded down to the control tick.

**Limits.** The midpoint plant produced overconfident preferences with mean absolute deviation from .5 of .312 vs .255 at end. With delayed response only on offers four to six, end error rose to .273 vs .089 for reset. These are repeated measurements in the same four rooms. No commanded motion or play changed. Check whether knowing the model actually changes the best action before pursuing a switching estimator.

Run `python -m scripts.continual.travel_memory_score` in the research environment. 3.34 CPU seconds.
