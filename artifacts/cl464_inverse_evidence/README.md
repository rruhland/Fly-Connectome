# CL464 · Better reconstruction would select fast learning everywhere

[Plan](PROTOCOL.md) · [Reissue](../../scripts/continual/inverse_evidence.py) · [Results](results.json)

The [history wrapper](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/mini_gym/envs/wrappers/history_wrapper.py) and [student actor](https://github.com/Improbable-AI/rapid-locomotion-rl/blob/main/mini_gym_learn/ppo/actor_critic.py) in the [Rapid Locomotion](https://arxiv.org/abs/2205.02824) codebase turn recent observations into context for the current motor. Here we tested whether a short public history could directly identify the useful inverse from the errors of two online learners. No privileged teacher factors, task labels or gradient updates enter the comparison.

Reissue every CL460 online command. At each new reading, each model uses the achieved position and speed to estimate the intended action two ticks earlier. Score before updating on that reading, keeping the histories identical. This uses hindsight on the just-observed movement only. It does not evaluate a future physical consequence. Values below are summed squared errors through tick 16 in millionths of squared normalized command units.

| Release | Table | Fast | Better physical count |
|---|---:|---:|---|
| Center | 9000.12 | 8986.35 | Table, 8 vs 7 |
| Combined changes | 10512.34 | 10495.78 | Fast, 6 vs 3 |

The fast model still won the prediction comparison at tick 30 and over the complete histories, and on all four quarter-count phase perturbations. It would make the wrong choice on center. The independent learning_confidence review also suggested checking sustained signed settling error at the first three exchanges after initial rounding. At ticks 6, 8 and 10 the elbow alone stayed off target on the changed release, with no persistent error on the original. A negative quarter-count phase removed it and positive phase marked three axes on both. These sensitivity checks hold actions and physical history fixed. Reject both as signals for choosing the motor. The altered command on changed physics in CL462 first occurs at tick 16, already after first contact.

Run `python -m scripts.continual.inverse_evidence`. Primary, offline timing unmetered.
