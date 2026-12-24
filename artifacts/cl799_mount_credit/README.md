# CL799 · Exact angle assistance after release saved only one active pair

[Protocol](PROTOCOL.md) · [Assisted actor](../../scripts/continual/mount_credit.cjs) · [Simulation](../../scripts/continual/mount_credit.py) · [Verification](../../scripts/continual/mount_credit_score.py) · [Results](results.json)

**Do not pursue this correction.** On all 24 tilted [CL798](../cl798_unseen_mount/README.md) starts supply the true mounting angle to the pitch objective, subtracting it from the original direction. Early uses it from the first provisional opening. Later waits until the optical count first changes. Keep the direct movement readout, learned response, motion bounds, verification and stop logic unchanged. No physical tests. This assisted experiment only checks one way to use perfect information.

| Angle supplied | Contacts 2 / 3 | Active 2 / pairs | Speed at second, mm/s | Radius at second, mm | Motion changed before 2 / median lead ms | Edge losses | Near Ready |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 19 / 1 | 13 / 0 | 122 | 58 | — | 24 | 1 |
| Early | 16 / 3 | 10 / 1 | 132 | 63 | 16 / 213 | 22 | 3 |
| Later | 17 / 2 | 9 / 0 | 54 | 60 | 15 / 83 | 24 | 3 |

No active sequence through fourth. Medians are conditional on second contact. On the +3° mount early assistance changed median realized pitch at second contact from +3.04° to +.85°. Outgoing shaft speed fell from +334 to +219 mm/s. On −3° it changed pitch from −.89° to +1.93°, speed from −204 to −70 mm/s, and saved the sole pair. The initial passive rebound had already sent the ball toward the edge. Changing the pitch objective can also move the face away from the arriving ball.

All eight held descents per arm had zero activation and writes. Reversals per moving second were 14.72, 13.39 and 13.19, jerk per speed 636, 610 and 660 s⁻² and median post-expiry movement 2.01°, 1.73° and 1.69°. Unequal duration and failure rates confound smoothness. About 180.10 Python CPU seconds excluding Node.

## Reproduce

Use the [CL775 environment](../cl775_launch_energy/README.md) and the committed source records from earlier studies. Run from the repository root.

```sh
python -m scripts.continual.mount_credit
python -m scripts.continual.mount_credit_score
python -m pytest -q tests/test_mount_credit.py
```
