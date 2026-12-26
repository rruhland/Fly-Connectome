# CL1314 · Resume a learned motion profile

[Bundle](motion-profile.zip) · [Quick start](START.md) · [Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/servo_profile.py) · [Evaluation](../../scripts/continual/servo_profile_score.py) · [Data](results.json)

**The saved Desk 65 model helped on later Desk 65 recordings and hurt on simulated setups.** Use [CL1315](../cl1315_body_choice/README.md) when the match is unknown.

Save the [CL1313](../cl1313_servo_state/README.md) state after public attempts 41–50. Restore it before attempt 51. Predictions on all eight later activations and the final learned state matched uninterrupted practice exactly. The offline reader also accepts numeric Ready v3 logs. It uses relative angles and issued references, rejects exact repeated histories and requires 20–50 ms intervals. It has no access to the arm.

| Mean absolute error, degrees | Desk first | Desk all | Simulation first | Simulation all |
|---|---:|---:|---:|---:|
| Resume Desk and update | .07699 | .06946 | .05391 | .03611 |
| Start from table and update | .10356 | .07558 | .03759 | .03095 |
| Reset to table each activation | .10356 | .10281 | .03759 | .04172 |

Simulation uses 31 active CL1310 online traces converted to numeric Ready logs. Average over four rooms after pooling intervals within each room. First measures the first active drop. Unlike CL1313, this replay uses only the active recordings with no setup practice. Even on the last two simulated offers, the resumed model had .02526° error versus .02415° from the table model with continued learning. The histories come from different policies and conditions. This is evidence of harmful reuse in prediction, with no new physical trial.

Rebuild with `python -m scripts.continual.servo_profile_score` using the [CL1312 source](../cl1312_real_reversals/README.md). CPU 5.30 s.
