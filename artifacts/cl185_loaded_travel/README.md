# CL185 · Learning where the arm will be when the ball arrives

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/travel_samples.py) · [Model](../../scripts/continual/loaded_travel.py) · [Evaluation](../../scripts/continual/loaded_travel_score.py) · [Results](results.json)

From the current angles, target references and proposed commands up to a deadline, predict two measured angles at that time. A simple follower limits joint travel toward each reference to .045 rad per control. Learn corrections to that prediction from angle changes, reference movement and alternate speed bounds. The update accumulates a covariance matrix and a cross product, with no backpropagation. The predictor never receives the ball, result, target pose or launch identity. An offline teacher sets the deadline.

Replaying 1,842 archived native branches reproduced every closest approach and nominal award. Practice used 525 ordinary drive trials on 31 launches, excluding all later and CL184 launches. At six-tick intervals through tick 30, 2,494 of 2,625 attempted measurements were present. Only finite samples entered the fit. The single-movement control used the first branch per launch.

| Predictor | Mean error on 707 separate movements | Mean error on 172 early hard movements | Separate nominal legal kept of 203 | Three-height legal kept of 138 |
|---|---:|---:|---:|---:|
| Final reference | .2502 | .7727 | 203 | 138 |
| Signed travel cap | .1661 | .3646 | 202 | 138 |
| Step-by-step cap | .1640 | .3334 | 202 | 138 |
| After one launch | .1663 | .3704 | 203 | 138 |
| After eight | .0546 | .2427 | 199 | 138 |
| After 31 | .0411 | .2225 | 199 | 138 |
| One movement per launch | .0598 | .2212 | 195 | 137 |
| Nearest practice correction | .0634 | .2252 | 196 | 138 |

The errors average absolute pan and shoulder error in radians. On the separate 22 launches, full practice reduced error 75% against the best fixed estimate. On seven early CL184 arrivals it reduced error 33%. Multiple branches per arrival are correlated. The last two columns apply the registered .45 rad discrepancy cutoff to the scheduled target posture. The full fit kept 468/707 candidates, 357/394 actual contacts, all five nominal legal options on the earlier CL149 control 17 including both three-height wins, and none of the 172 early failed trials. On the early cut of control 17 it also dropped seven contacts with no awards.

**Only the first-launch fit passed the strict filter gate.** It used seven movements from one launch, had worse errors than the simple follower and did not maintain retention as it learned. Reject the cutoff. An explanatory comparison using the actual angles instead of predictions still discards three legal movements. A shifted time or different pose can also return the ball. [CL186](../cl186_ranked_faces/README.md) tests a soft ranking.

Recount with `python -m scripts.continual.loaded_travel_score` in the project environment. The travel_samples module regenerates missing shards with four CPU workers. Native replay used 65.18 CPU seconds and evaluation about .37 seconds after archive loading.
