# CL798 · A three-degree error erased every active pair

[Protocol](PROTOCOL.md) · [Tool and imaging change](../../scripts/continual/unseen_mount.py) · [Replay](../../scripts/continual/unseen_mount_score.py) · [Results](results.json)

**Prioritize learning the tool's orientation before release.** Rotate the blade ±3° around its center relative to the gripper. Apply the change to every exposure and collision, preserving the wrist camera's gripper attachment and the original normal-direction flex assumption. No offset enters the controller. Reissue the same twelve releases at each orientation using .70 or .82 restitution, both simulated bodies, rigid and flexible tools, two exposure profiles and zero or repeated settling in both directions. Four held descents per orientation remained still. All released drops activated with no early writes.

| Tilt | Optical pairs | Drift / rise in radii | Interval ms | Speed along shaft after first, mm/s | Contacts 2 / 3 | Radius at 2, mm | Active 2 / pair / through 4 | Total active / in band |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Level | 12 | +.14 / 4.31 | 304 | +12 | 12 / 12 | 20 | 10 / 8 / 6 | 32 / 12 |
| +3° | 9 | +2.66 / 4.24 | 288 | +187 | 9 / 0 | 58 | 8 / 0 / 0 | 8 / 2 |
| −3° | 10 | −2.68 / 3.93 | 304 | −172 | 10 / 1 | 59 | 5 / 0 / 0 | 5 / 1 |

Medians use available observations. The [CL795](../cl795_desk_landmarks/README.md) optical lows are calculated separately from the simulator events. Every measured positive-tilt displacement exceeded 1.5 radii. Its scale resembles the eight selected Desk 65 activations, median +2.41. Rise was still higher than the desk median 2.19 and intervals longer than 224 ms. R8 had a different opening. Neither the angle nor the mechanical cause has been established for that arm.

Every tilted run ended at the edge within two seconds. Near-Ready counts were two, zero and one in table order. Reversals per moving second were 16.08, 13.76 and 15.00, jerk per speed 646, 584 and 734 s⁻², and travel after expiry 1.36°, 2.10° and 1.82°. Short losses change movement duration. About 126.14 Python CPU seconds excluding Node. [CL799](../cl799_mount_credit/README.md) supplies the true angle as an intervention.

## Reproduce

Use the [CL775 environment](../cl775_launch_energy/README.md) and the committed source records from earlier studies. Run from the repository root.

```sh
python -m scripts.continual.unseen_mount
python -m scripts.continual.unseen_mount_score
python -m pytest -q tests/test_unseen_mount.py
```
