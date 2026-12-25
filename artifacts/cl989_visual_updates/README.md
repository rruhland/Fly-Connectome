# CL989 · When the camera cannot see what changed

[Protocol](PROTOCOL.md) · [Learners](../../scripts/continual/visual_updates.py) · [Replay](../../scripts/continual/optical_replay.py) · [Checks](../../scripts/continual/visual_updates_score.py) · [Results](results.json)

**All four controllers moved on a held descent, 98924. Reject every variant for use.** The ordinary collector halted at this failure. The study records the failed permission check and includes every release and hold for diagnosis. [CL990](../cl990_descent_shape/README.md) examines the departure and [CL991](../cl991_descent_replay/README.md) checks the actual simulated commands. The held trial gave no optical lesson.

In [CL988](../cl988_one_lesson/README.md) one observed outcome and a series of paired views sufficed. Here the wrist rotates with the grip while the external camera moves. In one change per history the external scene is familiar from a pause. In another the background changes too. Counterbalance the order. No change labels enter the learner.

| Method | Active pairs / through fourth on 36 | Total active hits | Mean absolute tilt | Hits on eight follow-ups without an external match | Hits on eight with a match |
|---|---:|---:|---:|---:|---:|
| CL987 one intermediate view | 20 / 14 | 79 | .88° | 24 | 12 |
| CL988 one lesson with recursive visual transfer | 20 / 14 | 80 | .85° | 19 | 17 |
| Recursive with new flight outcomes | 21 / 14 | 81 | .74° | 24 | 14 |
| Recursive with uncertainty weighting | 22 / 15 | 83 | .74° | 24 | 15 |

The new estimator stores a mean and variance with each appearance. Propagate the newest external match or, if unavailable, the newest wrist match. Add independent .45° uncertainty per step. For a public flight observation, combine its correction with the prediction by inverse variance, letting an unexpectedly large error increase prior uncertainty. The .45° noise level and variance growth are modeling assumptions. Updates are local and require no backpropagation.

- On eight follow-ups without an external match, adding later outcomes to the recursive learner reduced error from 1.23° to .63°. It gained two active pairs, lost one and missed the required net gain of two. Five more hits, only two extra after removing the best gain. On the linked follow-ups it gained one pair but lost three hits. Overall, removing the strongest gain gave a two-hit deficit.
- Weighting by uncertainty added one pair and two hits vs using the last observation directly. It added two pairs and four hits vs CL987. Both small benefits survived removing the best single gain. No pair displaced. On the .74 ball it reached nine pairs and 29 hits vs 13 pairs and 54 hits for .83. No cold start reached an active pair (four attempts), mean tilt error 2.18°. All controllers missed five of the 36 starts and median longest remained two.
- Filter vs direct overwrite on 44.10 matched seconds each, measured turns 15.37 vs 15.22/s, rapid turns 3.11 vs 3.04/s, median jerk/speed 695 vs 696. Overwrite vs one lesson on 41.27 seconds, 15.07 vs 15.68 turns/s and 3.05 vs 3.51 rapid turns/s. All passed the relative movement screen and failed the held-descent screen.

Four fresh simulated histories of nine drops and two held descents, two seconds each, CL985 roll, two cameras, assisted preparation and passive opening. The first drops immediately after changes were only four per condition. No evidence for safe operation, general transfer or sustained play.

With CL987 dependencies run `python -m scripts.continual.native_batch visual_updates 0 1 2 3` then `python -m scripts.continual.visual_updates_score`. Reconstruct estimates from measured histories. Replay each unique preparation on each start after checking identical cached traces. 363.08 Python CPU seconds excluding Node for successful generation and audit.
