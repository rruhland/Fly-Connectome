# CL1261 · Learn what angle follows a command

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/pose_forecast.py) · [Evaluation](../../scripts/continual/pose_forecast_score.py) · [Results](results.json)

Fit 407 completed examples from CL1251 online play. At each public optical deadline predict the difference between the angle reached and the angle expected if the latest command were held. The 18 inputs describe motion, command changes, remaining time, optical demand and current response. Update a ridge fit only when both readings needed for the fractional deadline have arrived. Retain weights and uncertainty between offers within each room. Transfer only weights from prior training.

Mean absolute pitch error in degrees for archived CL1253 balanced. Near means a predicted lateral displacement above 30 mm in magnitude. Contact rows compare against simulated face angle at impact, using the first forecast with deadline within one tick of that impact. All other rows use encoder pitch at the deadline.

| Sample | Count | Hold | Frozen transfer | Cold updating | Reset each drop | Carried transfer |
|---|---:|---:|---:|---:|---:|---:|
| All | 379 | .893 | .431 | .539 | .474 | .462 |
| First drops | 44 | .810 | .640 | .736 | .578 | .578 |
| Later | 335 | .904 | .404 | .513 | .460 | .447 |
| Near | 235 | .872 | .417 | .494 | .430 | .433 |
| Edge-ending drops | 185 | .910 | .456 | .572 | .461 | .464 |
| Contact | 81 | 1.556 | .677 | .852 | .719 | .699 |
| Near contact | 43 | 1.453 | .632 | .726 | .645 | .651 |

Carried transfer improves near error 46% vs hold after removing the best room. On CL1260 track near decisions, .825 falls to .429 with learning or .392 frozen. The transferred forecast explains much of the error. Updating has no clear advantage here. Forecasts overlap and share trajectories. A change in behavior can change the movement being predicted. [CL1262](../cl1262_follow_edge/README.md) tests this in play.

Run `python -m scripts.continual.pose_forecast_score`. Python CPU 3.59 s.
