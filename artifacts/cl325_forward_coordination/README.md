# CL325 · Repeated evidence restores more hits but still erodes standard play

[Plan](PROTOCOL.md) · [Forward model](../../scripts/continual/forward_coordination.py) · [Native comparison](../../scripts/continual/forward_coordination_trials.py) · [Results](results.json)

Retain the CL324 action and evaluation harness. Learn how the ordinary body responds to a commanded reference change from 103 prior regular table histories. Estimate the unknown linear relationship between sent and delivered joint increments. Represent uncertainty in 25 map entries with 50 symmetric points. Reconstruct possible reference histories only for actions already taken. Predict each subsequent encoder sample from its measured predecessors and the candidate reference history. Update the distribution for the next shot with the difference between actual and predicted encoder motion. The cubature method uses the measurement covariance and cross-covariance update illustrated in [FilterPy](https://github.com/rlabbe/filterpy/blob/master/filterpy/kalman/UKF.py#L467-L510). No derivative calculations or rollout search.

| Policy | Unchanged legal / stable | Positive legal / stable | Negative legal / stable |
|---|---|---|---|
| Carry | 25 / 24 | 18 / 15 | 24 / 17 |
| Frozen | 29 / 28 | 4 / 1 | 10 / 9 |
| First transition history only | 29 / 26 | 10 / 8 | 10 / 8 |
| Apply diagonal changes only | 28 / 26 | 3 / 2 | 11 / 11 |
| Reverse correction | 26 / 21 | 1 / 1 | 3 / 3 |
| Assume perfect tracking | 10 / 6 | 8 / 3 | 7 / 6 |
| Simple two-step tracking | 24 / 20 | 17 / 10 | 20 / 17 |
| Last movement only | 31 / 27 | 8 / 4 | 13 / 10 |
| Supplied true map | 29 / 28 | 29 / 28 | 29 / 28 |
| Shuffled motor practice | 23 / 18 | 3 / 2 | 8 / 8 |

Under positive and negative changes the learner gained 15 and 16 wins, displacing one and two. After the first five experiences per group it won 15 and 19 of the remaining 25, versus 6 and 5 with only the initial experience. Groups improved in both settings. Most of the advantage is also available with a simple servo approximation. The learned model adds five wins pooled over the two changes. The same 40 development inputs were used across settings and in CL324. No independent replication, switch test or live play.

**Reject automatic application.** It saved one and displaced five on the ordinary arm. Even a biased forward model may produce updates under unchanged dynamics. Stop modifying the forward estimator on this data. Test whether experience can determine the reliability of applying these updates. Require evidence before making a retention claim.

The scorer reconstructed all issued commands. Frozen and supplied controls matched CL324 including encoder traces and stability checks. Worker CPU 70.51 s for 1,952 branches. Two of 120 carry updates exceeded the 16.67 ms cycle. P99 was 18.33 ms with a maximum of 37.94 ms. The map is only needed on a subsequent shot here. Under CL161 settings run `python -m scripts.continual.native_batch forward_coordination_trials 0 1 2`, then `python -m scripts.continual.forward_coordination_trials`.
