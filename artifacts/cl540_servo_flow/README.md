# CL540 · A new movement controller lost ground when it learned from itself

[Protocol](PROTOCOL.md) · [Implementation](../../scripts/continual/servo_flow.py) · [Verification](../../scripts/continual/servo_flow_score.py) · [Tests](../../tests/test_servo_flow.py) · [Results](results.json)

Use 593 distinct public movement records, including interrupted movements and losses, from CL349, CL384, CL405 and CL459. Some share starts. The initial examples came from assisted play. At the cue choose a neighborhood of 80 approaches from the forecast, direction and outcome. Each cycle, interpolate the current sample in each example by fractional time. Fit a local affine response for success at the current measured incoming ball state. Add restoring velocity for deviations of current joint readings and references from each example. Issue a clipped rate on each of five joints. The intervention changes the full movement, with new camera and encoder readings on its own trajectory. Keep the established cue, initial forecast, frozen direction preference, interface limits and automatic recovery.

| 24 complete starts per policy | Returns | Median | Immediate losses | Best | First / last 12 |
|---|---:|---:|---:|---:|---:|
| Append across starts | 50 | 2 | 4 | 5 | 24 / 26 |
| Freeze at 593 | 77 | 2 | 4 | 13 | 38 / 39 |
| Reset additions at each start | 79 | 2 | 4 | 12 | 33 / 46 |
| Append without ongoing ball or joint feedback in the strike | 62 | 2 | 3 | 7 | 31 / 31 |
| Earlier CL486 | 69 | 3 | 3 | 11 | 44 / 25 |

**Close this update.** The 27-return deficit against frozen spans both halves and cannot be explained by the 13 alone. Frozen and reset increased total over CL486, while lowering median. Their four immediate losses occurred on the same starts as the carried learner. Later incoming trajectories depend on earlier movements. Counting the first different command identifies when a policy could affect the result, without implying subsequent balls are matched. No fresh launch panel was consumed.

## Mechanism and next experiment

A new example contributes the very action the learner already issued and a single outcome for the entire attempt. This is weak information about which command to change. The changing local regression can also alter velocities far from the time of the failure. These are possible mechanisms for the deficit. The result does not establish that feedback or memory is generally harmful. The no-feedback comparison combines two inputs and only tests the appending policy.

[Ross, Gordon and Bagnell, Algorithm 3.1](https://proceedings.mlr.press/v15/ross11a.html) collects states visited by the changing policy and asks an expert what action to take there. The [imitation implementation](https://github.com/HumanCompatibleAI/imitation/blob/master/src/imitation/algorithms/dagger.py#L245-L283) stores the expert action even if the robot acted. The distinction matters here. Before another live trial, collect actual paired outcomes under independent continuous policies on identical public prefixes in training simulations. Train a direct correction from *differences* in the actions and results. Separate demonstration acquisition from any later effect of real online updates. No expert query at deployment, and no backpropagation.

## Verification

Online added 73 examples by the last action. The final fault had no later start to consume it. The online player lost opening 8395 relative to CL486 and saved none. The opponent returned all 50 legal shots, with 34 changes on multiple dimensions and 13 back-to-back changes. Frozen and reset each had one opponent miss. The count persisted across the replacement serve. Online policy p99 was 2.18 ms, two calls exceeded 16.67 ms and 1,067 of 7,832 camera plus policy cycles were late. This simulation benchmark does not demonstrate real-time operation.

All 96 new games passed independent command reissue and native replay. Run under CL486 settings with `python -m scripts.continual.native_batch servo_flow 0 1 2 3`, then repeat with 4 5 6 7 and run `python -m scripts.continual.servo_flow_score`. Primary, 1,448.29 worker CPU seconds and 300.00 + 277.14 seconds elapsed with concurrent studies.
