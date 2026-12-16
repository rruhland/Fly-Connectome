# CL333 · Table calibration hurt the wrist-only first drop

[Protocol](PROTOCOL.md) · [Motor transfer](../../scripts/continual/wrist_coordination.py) · [Verification](../../scripts/continual/wrist_coordination_score.py) · [Results](results.json)

Each CL330 recognition panel ended after 16 actual table games. Reconstruct the final learned mapping from public actions and encoders including all arm faults. Keep the corresponding hidden command coupling. Switch to a centered release, wrist RGB and two previously unpracticed combinations of gravity, mass, drag, actuator gain, damping and delay per panel. Limit the observation to two simulated seconds. All conditions start from the same measured joint configuration within a release. The CL316 wrist readout supplies a designed vertical and horizontal objective to the same per-cycle joint servo. The calibration, table-derived collision estimate and mount information are shared. The mappings stay fixed while wrist visual feedback revises commands. No prior wrist trials train the maps.

| Map | Scored flights in four releases | First rise absolute error | First four mean error | Horizontal drift |
|---|---|---:|---:|---:|
| Table memory | 5, 3, 5, 6 | 2.91 cm | 4.02 cm | .99 cm |
| Identity | 5, 6, 5, 6 | 2.21 cm | 1.89 cm | .55 cm |
| Other panel | 5, 6, 5, 6 | 2.33 cm | 1.69 cm | .65 cm |
| Supplied true mapping | 5, 6, 5, 6 | 2.58 cm | 1.45 cm | .45 cm |

**Stop this transfer.** On the second release the remembered mapping led to rises of 10.9, 6.9 and 31.8 cm, then a drop after 75 ticks. A missing rise counts as 14 cm absolute error. Mean first-four error increased on both panels. The true mapping had the best first-four error but failed to improve the first rise over identity. This limits what can be attributed to better command identification alone. Opposite memory also outperformed identity over four flights. No physical trial or inference about success with an unknown real interface.

A second world verified all commands, RGB digests, native events and gripper separation. The public actor reissued 1,875 actions. Policy-only p99 was 3.72 ms with no deadline misses. All complete wrist rendering loops missed 16.67 ms. Worker CPU 236.59 seconds in the world runs, excluding startup, reconstructing the maps, scoring and compilation. In a scratch checkout under CL161 settings run `python -m scripts.continual.native_batch wrist_coordination 0 1 2 3` then `python -m scripts.continual.wrist_coordination_score`.
