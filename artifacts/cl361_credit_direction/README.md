# CL361 · Preserve evidence outside the camera's direction of uncertainty

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/credit_direction.py) · [Physical comparisons](../../scripts/continual/credit_direction_trials.py) · [Checks](../../scripts/continual/credit_direction_score.py) · [Scores](results.json) · [Tests](../../tests/test_credit_direction.py)

At a measured crossing, compare the original incoming estimate with the observation two ticks later using CL339's free-flight correction. This yields a vector of revisions in the predicted height, time and velocities. Normalize by the same scales as the existing table learner. If the vector is **r**, model the noise covariance as **I + rrᵀ**. Apply the inverse using a rank-one update to the information matrix and vector in the standard two-parameter online fit. Evidence along the revision is attenuated by 1/(1 + ‖r‖²). Orthogonal components retain their weight. All finite observations still contribute immediately. No task outcome, collision time, known material or test identity enters this computation. The uncertainty model uses a designed source of disagreement and the current table-specific features.

Use the same 27 later arrivals in four conditional sessions with identical archived lessons across methods. Two ordinary sessions start with a real misleading optical pair from 13000 or 15198. Both are disjoint from the following 27. The other two sessions begin with no such observation and use changed table dynamics. One goal per launch, preserved across sessions. Only the external histories carry forward. Each opportunity is isolated at its native cue. The two ordinary challenges share the evaluation roster. No streaks or independent replication.

| Rule | Ordinary after 13000 | Ordinary after 15198 | Changed 53 | Changed 65 |
|---|---:|---:|---:|---:|
| Directional uncertainty | 19 / 19 | 20 / 19 | 18 / 13 | 14 / 9 |
| Original accumulation | 1 / 0 | 17 / 14 | 18 / 13 | 14 / 9 |
| Subtract predicted revision | 20 / 18 | 20 / 19 | 18 / 12 | 12 / 8 |
| Scalar timing weight | 19 / 18 | 19 / 18 | 17 / 13 | 11 / 7 |
| Latest only | 20 / 18 | 20 / 18 | 13 / 8 | 11 / 9 |
| Frozen | 19 / 18 | 19 / 18 | 8 / 3 | 5 / 1 |
| Original without injected lesson | 20 / 19 | 20 / 19 | 18 / 13 | 14 / 9 |

Legal / stable at ±1 mm out of 27. Compared to original accumulation the new method saved 19 and displaced one in the first challenge, then saved four and displaced one in the second. All legal results matched original on both changed surfaces. In the first five offers it scored 3 and 4 on ordinary, 2 and 2 on changed, against 0, 1, 2, 2 for original and 4, 4, 0, 0 frozen. On changed surfaces the simple scalar rule lost four net returns. All baseline ordinary frozen commands, contacts, sides and stability verdicts matched CL350.

**Advance to [whole games](../cl362_live_credit/PROTOCOL.md).** The test protects later play after specific historical mistakes. It does not yet show superior continual learning in a self-generated stream. 1,504 native branches and 99.16 worker CPU seconds. Median, p99 and maximum update times .334, 1.956 and 4.476 ms including the transient estimate. Run `python -m scripts.continual.native_batch credit_direction_trials 0 1 2 3` then `python -m scripts.continual.credit_direction_score` under CL161 settings.
