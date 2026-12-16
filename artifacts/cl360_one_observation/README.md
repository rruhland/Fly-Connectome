# CL360 · One optical update caused a long collapse

[Protocol](PROTOCOL.md) · [Counterfactual](../../scripts/continual/one_observation.py) · [Checks](../../scripts/continual/one_observation_score.py) · [Results](results.json)

Replay CL359's accumulated controller end to end. Withhold one update to the table model after the third incoming cue on launch 13000. Keep the depth feedback and all other computations, including later table updates. The update was selected after seeing this failure, making the omission a diagnostic only.

The public y velocity at tick 227 was −1.91 m/s. One tick later it was −4.56 and by tick 230 it was −5.02. The measured crossing arrived much earlier than estimated. The table learner accumulates precision and prediction error against the **original** cue. A large disagreement before the ball reached the table entered persistent memory as a change in surface behavior. The longitudinal coefficient went from .00062 to −.256. Eighteen starts later the last opening still read approximately −.159.

| Result | Original | Omit one update |
|---|---:|---:|
| Initial six games | 14 | 14 |
| Following 18 games | 2 | 33 |
| Median in those 18 | 0 | 2 |
| Immediate failures in those 18 | 16 | 3 |
| All 24 total | 16 | 47 |

The first six games matched exactly on actions, observations, cards, requests, events, placements and scores. Afterward, 14 streaks improved, none shortened and 13 openings were regained without displacing any. The gain is 27 after removing the largest difference. The effect includes all consequences of subsequent changes in state, action and opponent replies. The result isolates the original write as a cause under this seed order. It does not prove all large optical errors should be ignored. The diagnostic still finished below CL349 center.

Independent replay rechecked all contacts, counts and joint histories. No opponent misses. The policy p99 was 2.04 ms and maximum 15.81 ms. The camera loop missed 1,165 deadlines in 7,315 cycles. Worker CPU 184.02 seconds. Run `python -m scripts.continual.native_batch one_observation 0` then slot 1, followed by `python -m scripts.continual.one_observation_score` in the CL161 environment. See [CL361](../cl361_credit_direction/README.md) for a general alternative that uses only causal evidence.
