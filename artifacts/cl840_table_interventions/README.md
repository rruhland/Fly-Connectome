# CL840 · A changed action was usually more costly but its effect was hard to predict

[Protocol](PROTOCOL.md) · [Collector](../../scripts/continual/table_interventions.py) · [Analysis](../../scripts/continual/table_interventions_score.py) · [Results](results.json) · [Tests](../../tests/test_table_interventions.py)

**Stop before transfer.** Matching the starting state and changing one reference addressed [CL839](../cl839_excess_motion/README.md)'s feedback problem. The fitted change in cost failed to predict the magnitude of actual changes even on other table opportunities. The direction was often correct simply because adding a perturbation to an existing movement usually increased cost or made no difference.

## Additional practice in native simulation

Use all 70 [CL636](../cl636_action_sense/README.md) historical branches. Recreate each native prefix and controller history. For four predetermined ticks per branch, change one pitch command by .20 in either direction (a quarter step). Restore the original reference after one or two native intervals by the opposite correction. The latter offsets the original targets over two intervals, preserving the underlying changes. It is a slower observation test, not a 30 Hz actuator. Keep only cases with identical references after restoration and equal measurements up to the intervention. Enforce limits. Verify the historical path against CL636 and independently reissue all command sequences for agreement on legal, approach, exit and landing. Later commands are the original open-loop requests. Terminal zero padding applies beyond the historical sequence. No later motion enters features.

632 contrasts survived out of 1,120. Insufficient historical motion excluded 60, command bounds 37 and reference clipping or failure to restore subsequent targets 391. No accepted contrast lost its 100 ms window. The one-tick branch changed eventual legality on seven comparisons and the two-tick branch on 14. These are correlated forks with fixed later commands, with no new game results.

## Effect prediction

Fit on slots 0–2, test on slot 3 (eight distinct launch IDs, no overlap). Pitch-axis inputs at the decision are the proposed change, two previous changes, reference gap and two previous encoder changes. Normalize by .8 times the table step. The two-interval comparison uses a pair of ticks for each past change, keeping the current proposal alone. Excess is total absolute travel minus net distance. Acceleration is the sum of squared changes in velocity increments starting from the last observed increment, in the same normalized units. Both use 100 ms on the altered axis.

Fit a ridge estimate on the difference of quadratic features and difference of labels. Only six terms involving the issued change can vary. The observational control fits all 21 terms on one unmodified example per opportunity, tick and axis. Simple controls score changes in squared issued increment or squared difference from the preceding increment. Inspired by [Krishnamurthy et al., Semiparametric Contextual Bandits](https://proceedings.mlr.press/v80/krishnamurthy18a.html) and the [closed-loop identification example](https://baggepinnen.github.io/ControlSystemIdentification.jl/stable/examples/closed_loop_id/). Here both actions are observed via simulation, so differences cancel the shared starting conditions directly. There is no online bandit guarantee.

| Reference duration / cost | Train / test | Held correlation, contrast / observed / velocity / acceleration | Proposed reductions | Better / worse | Net cost change after removing best launch |
|---|---:|---:|---:|---:|---:|
| One tick, excess | 222 / 95 | −.002 / .000 / .022 / −.266 | 20 | 1 / 1 | +.167 |
| One tick, acceleration | 222 / 95 | .038 / −.002 / .001 / −.098 | 10 | 1 / 1 | +.024 |
| Two ticks, excess | 221 / 94 | .002 / −.038 / .017 / −.058 | 20 | 0 / 1 | +.272 |
| Two ticks, acceleration | 221 / 94 | .080 / .044 / .010 / .034 | 15 | 1 / 6 | +2.936 |

At native rate, 39/42 decisive excess signs matched, but 39 changes increased that cost and only three lowered it. Likewise 69/73 signs matched on acceleration, with 69 increases. The sharper distinction may be whether the motor is capable of responding at all and whether comparable movements occur across interfaces. Do not deploy the quadratic effect estimate.

## Reproduction

Use [CL161 settings](../cl161_pan_drive/README.md) with MuJoCo, the native compiler and four available CPU slots. The first collection attempts stopped on two audit issues. A negative landing side was interpreted as illegal and an unissued command after termination was compared with archival padding. The final replay checks both legal landing sides and all issued historical commands, then asserts zero padding. The published slots took 50.29 Python worker CPU seconds including scoring, excluding child compilers and interrupted attempts.

```sh
python -m scripts.continual.native_batch table_interventions 0 1 2 3
python -m scripts.continual.table_interventions_score
python -m pytest -q tests/test_table_interventions.py
```
