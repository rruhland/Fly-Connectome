# CL527 · The policy determines what the body can learn

[Plan](PROTOCOL.md) · [Controller](../../scripts/continual/conditional_drive.py) · [Checks](../../scripts/continual/conditional_drive_score.py) · [Results](results.json)

The [Walk These Ways actor](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym_learn/ppo_cse/actor_critic.py#L128-L140) conditions action on a context estimated from observation history, with a privileged teacher path. Here we tested a narrower question. Can public joint response select which part of a table-trained inverse to adapt? Our test uses no teacher, labels or backpropagation. Each fast model updates from internal commands and observed motion on every cycle, with a diagonal prior centered at the table fit. Only the shoulder and elbow can take the fast outputs. All arms retain the reciprocal motor without explicit lateral or rise targeting. They still assume a level plane, gravity, registration and starting pose.

Add three substeps of actuator delay to the two CL517 high releases under the original read phase. Keep the same table checkpoint for every first attempt. Counts are consecutive qualified flights in up to six seconds.

| Arm | Lower | Upper | Total | First changed tick vs frozen |
|---|---:|---:|---:|---|
| Frozen | 15 | 8 | 23 | — |
| Ordinary online | 9 | 10 | 19 | 120 / 128 |
| Always fast proximal | 7 | 9 | 16 | 52 / 66 |
| Conditional | 15 | 8 | 23 | None / none |

**Stop the conditional rule.** The [detector](../cl525_relative_drive/README.md) never obtained its second wrist example on either conditional drop. It saw 19 and seven eligible proximal steps but just one wrist step each. All issued commands matched frozen on both delayed starts and in replay of both nominal traces. Always using the fast model generated three and five wrist samples and the same detector then fired at ticks 148 and 176. On the first of those runs credit had already stopped at tick 136. The fixed-trajectory test overestimated the information available under the controller that needed it. Lowering a count threshold would leave the read-phase ambiguity intact.

Next estimate the relative value of alternative response models on subsequent ordinary movements, using actual sample age. Test prediction and the time to first useful action separately. Preserve the frozen model as a control. These releases are familiar and cannot establish generalization to new release positions or real devices.

Use CL505 settings with the private simulation profile. Run `python -m scripts.continual.native_batch conditional_drive 0 1 2 3` then `python -m scripts.continual.conditional_drive_score`. Detector proposed by latent_transfer. Primary designed and tested the controller. 242.28 worker CPU seconds in 92.29 seconds elapsed.
