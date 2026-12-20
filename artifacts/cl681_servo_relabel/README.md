# CL681 · An informed change to the inverse made little difference in play

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/servo_relabel.py) · [Audit](../../scripts/continual/servo_relabel_score.py) · [Results](results.json) · [Tests](../../tests/test_servo_relabel.py)

Test a change of native actuator stiffness to 75% on all 93 CL510 approaches. Use the [paired CL679 responses](../cl679_paired_dynamics/README.md) to interpolate joint readings at 62.5% of the way from the original response to the weaker one. The amount is supplied for this diagnostic only. Fit the same inverse from the resulting observations, leaving the commands unchanged. An additional variant moves the requested reference and tracking offset in opposite directions to keep the same desired physical joint positions. Both the controller and inverse use public data. Each command is recomputed from current measured state. No new online estimator was trained.

| Readout | Legal | Stable | Saved / displaced vs frozen |
|---|---:|---:|---:|
| Rolling comparison | 70 | 66 | 11 / 0 |
| Frozen | 59 | 52 | 0 / 0 |
| Truncated to common lengths | 59 | 52 | 0 / 0 |
| Refit inverse | 59 | 52 | 0 / 0 |
| Shift requests | 60 | 52 | 1 / 0 |
| Refit and shift | 60 | 52 | 1 / 0 |
| Reverse both | 60 | 53 | 1 / 0 |

Stability requires legal returns at the center and both ±1 mm trials. Relative to 60 nominal CL640 wins the frozen controller gained one and lost two. Neither intervention gave a net stable gain over the changed frozen controller. Stop before trying to infer the stiffness. This small loss does not explain the main table deficit.

The body_reuse review suggested a check with known dynamics before spending effort on adaptation. We also read the student and teacher paths of [Walk These Ways](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym_learn/ppo_cse/actor_critic.py#L131-L139) and its [adaptation loss](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym_learn/ppo_cse/ppo.py#L167-L190). They separate policy actions from a context estimated from observation history, using privileged supervision and gradient updates. Our experiment only checks the value of context via measured paired responses and closed-form regression. No privileged supervision or gradient training of a deployed estimator. Paper downloads were unavailable.

Run `python -m scripts.continual.native_batch servo_relabel 0 1 2 3` then `python -m scripts.continual.servo_relabel_score`. Native intervention outcomes were independently replayed. Historical labels are checked on their original body only. Recorded CPU 96.85 s.
