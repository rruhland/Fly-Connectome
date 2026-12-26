# CL1501 · Preserve joint speed across a range of contact times

[Protocol](PROTOCOL.md) · [Learned correction](../../scripts/continual/velocity_window.py) · [Native trials](../../scripts/continual/velocity_window_trials.py) · [Scorer](../../scripts/continual/velocity_window_score.py) · [Branches](branches.json) · [Results](results.json) · [Tests](../../tests/test_velocity_window.py)

**Five weaker-racket openings survived all three ball heights, up from zero with the same practiced motor.** Nominal legal openings fell from eight to seven. The pooled body model did better at nominal height and nearly as well over all heights. Measured reversals increased in both conditions. Stop at the 24 paired development openings as planned. No player change.

## How earlier motion influences a new stroke

Learn an eight-sample finite impulse response for each joint from 8,208 public reference changes and corresponding encoder increments on CL651, excluding all evaluation launch IDs. For each [CL1493](../cl1493_interactive_credit/README.md) stroke use the public forecast, initial reference, learned terminal joint velocity and predicted impact time. Compute the linear mapping from rate corrections to five delivered velocity samples centered on that rounded impact tick.

Use a regularized linear solve to move predicted joint velocity toward the practiced terminal velocity throughout that interval. Penalize changes to predicted contact position and total reference displacement at weight 3 each. Penalize the size of the correction at .1 and its first differences at .6. Clip issued rates to ±.8. These are soft objectives except the action limit. This filter applies a fixed learned linear response without simulating trajectories or learning from the evaluation set. A pooled control averages the five responses, and a shifted control assigns the preceding joint's response cyclically.

The evaluator supplies the original practiced bank for stock, and weaker-response bank for medium to **all** methods within a condition. Bank assignment assumes correct prior identification. This study isolates a motor adjustment. Use two delayed writes, fixed initial forecast and no later revision. Check all 48 baseline opening hashes, step counts, contacts, exit velocities and legal decisions at nominal and ±1 mm against CL1493. All 192 nominal callbacks reproduced on independent applied command tapes. Every nominal opening contacted the ball.

## What the paddle and ball did

Stable requires legality at all three tested heights. Speed is the median minimum of five measured joint rates projected onto the unit vector of planned terminal velocity, in rad/s. Use identical available intervals, 23/24 on medium and 24/24 stock. The five samples span two ticks before to two ticks after the rounded prediction. It can include movement after actual contact. Forward is the median change to outgoing ball speed toward the opponent in m/s. Measured movement columns are averages over matched lengths.

| Racket and filter | Legal | Stable | Speed | Forward | Travel, rad | Turns | Jerk per speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Medium prior | 8 | 0 | 2.56 | 0 | 2.36 | 7.21 | 928 |
| Medium per joint | 7 | 5 | 3.33 | −.093 | 3.01 | 8.21 | 818 |
| Medium pooled | 11 | 4 | 3.31 | +.005 | 3.01 | 8.00 | 818 |
| Medium shifted | 7 | 2 | 3.39 | −.088 | 2.99 | 7.29 | 792 |
| Stock prior | 23 | 21 | 2.27 | 0 | 1.97 | 4.25 | 809 |
| Stock per joint | 23 | 19 | 3.11 | +.369 | 2.36 | 4.96 | 815 |
| Stock pooled | 23 | 18 | 3.10 | +.439 | 2.35 | 4.83 | 801 |
| Stock shifted | 22 | 17 | 3.07 | +.078 | 2.32 | 4.92 | 799 |

On medium the per-joint correction rescued 14177 and 4491 but displaced 7250, 14600 and 11479. Stable wins came on 6273, 9978, 11280, 9131 and 4491. Pooled rescued four nominal wins and displaced one. On stock per-joint nominal scores matched exactly, with one stable gain and three stable losses. Issued reversals rose from 1.17 to 3.58 per medium stroke and .67 to 1.83 stock. Greater speed along the intended joint vector is insufficient to predict forward velocity. [CL1500](../cl1500_impact_gap/README.md) documents the importance of contact geometry. Test signed velocity along the local face normal at the ball, jointly with contact location and stroke direction, before pursuing another rate transformation.

This uses earlier arm experience. There was no online filter update during these isolated opportunities, no complete-game test, and no hardware comparison. Reproduce in the study environment and a disposable checkout without this study's generated JSON files. CPU 42.44 s.

```sh
python -m scripts.continual.velocity_window_trials
python -m scripts.continual.velocity_window_score
python -m pytest -q tests/test_velocity_window.py
```
