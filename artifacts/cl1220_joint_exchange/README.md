# CL1220 · Does the joint lesson belong to one drop or the whole session?

[Protocol](PROTOCOL.md) · [Installations](../../scripts/continual/joint_exchange.py) · [Controller](../../scripts/continual/joint_exchange.cjs) · [Replay](../../scripts/continual/joint_exchange_score.py) · [Results](results.json) · [Tests](../../tests/test_response_return.py)

The answer depended on the flight. **Across-drop joint learning gained two powered seconds on weak rebounds and lost two pairs on strong ones** compared with restarting the arm model at each release. All players kept the same optical learning rule. Each saw its own consequences. The four [CL1219](../cl1219_response_return/README.md) installations changed grip and rebound. This uses the same 32 releases and four held offers as the changing panel.

| Joint model | Weak seconds / 16 | Strong seconds / 16 | Pairs | Through fourth | Total powered | Median / best |
|---|---:|---:|---:|---:|---:|---:|
| Continuous | 7 | 10 | 6 | 2 | 31 | 1 / 3 |
| Apply at next attempt | 6 | 10 | 6 | 2 | 30 | 1 / 3 |
| Restart per attempt | 5 | 10 | 8 | 3 | 32 | 1 / 4 |
| Freeze after calibration | 4 | 10 | 6 | 3 | 29 | 0.5 / 4 |

All pairs and longer runs were on strong responses. All players missed one activation, had no sustained preparation flags and left held offers inactive. Comparing continuous to restart, the extra seconds were 121913 and 121926. The pairs lost were 121929 and 121934, both on the same installation. Through fourth lost 121903 and 121921 and gained 121935. Rapid turns were 2.96 vs 2.61/s at matched exposure. Jerk divided by speed was 755 vs 754 per second squared. Applying updates immediately gave only one more hit over deferring them until the next attempt. No candidate passed all screens.

## Why no weak pairs?

For the continuous player, all seven powered seconds on weak drops led to actual third contacts. The median rise after the second was 48 mm, the next collision followed 177 ms later, the paddle was rising at only 16 mm/s there and the ball rose 11 mm. For the ten strong counterparts these medians were 117 mm, 304 ms, 64 mm/s and 80 mm. See `groups.carry` in the results, selecting active index 1 and grouping by level. Each contact stores speed in mm/s, rise and radius in mm and time in seconds. The [steady panel](../cl1219_response_return/stable/results.json) also had zero weak pairs in eight powered seconds.

These are post hoc diagnostics conditioned on the first success. They support preparing for a short upcoming flight before fully observing its descent. They do not justify passing a ball label or toggling models by simulator condition.

## Checks

Restart copies the joint parameters and covariance from the first preparation at each new attempt. Between attempts the delayed control learns from all readings. It holds the applied coefficients fixed during active play. Both maintain the real recent command buffer. Replay independently reconstructs the regression from previous measurements and checks each prediction, applied weight and first decision difference. On the first offer restart exactly matches continuous and deferred matches frozen.

Run `python -m scripts.continual.native_batch joint_exchange 0 1 2 3` then `python -m scripts.continual.joint_exchange_score`. Python CPU 356.09 s generation and 100.45 s verification, excluding Node. CL1219 controls reused. No physical use.
