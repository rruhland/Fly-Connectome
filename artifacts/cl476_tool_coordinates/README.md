# CL476 · A table contact changed the very first write in a new game

[Plan](PROTOCOL.md) · [Policy](../../scripts/continual/tool_coordinates.py) · [Reissue](../../scripts/continual/table_mount_score.py) · [Scores](results.json) · [Tests](../../tests/test_tool_coordinates.py)

Use the same single public table contact and first drop as [CL474](../cl474_table_mount/README.md). Add the estimated tool rotation to the wrist encoder for the motor and subtract it from the outgoing reference before enforcing the per-write limit. The initial supplied reference describes the nominal tool. All movement starts at release, including alignment. There is no motion routine to get ready, static survey or bounce practice. Every moving recipient uses the reciprocal response except the posture-only control, which just translates the nominal reference. Frozen retains the same table lesson while stopping inverse motor learning on the drop.

| Six-second trial | Nominal | +6.303° | −6.303° |
|---|---:|---:|---:|
| Translated, online | 7 | 4 | 4 |
| Translated, frozen | 8 | 8 | 5 |
| Signed 3° | 2 | 2 | 1 |
| Opposite | 5 | 1 | 1 |
| Translation without ball response | 3 | 3 | 2 |
| Sensory correction only | 7 | 1 | 1 |
| No angle | 7 | 1 | 1 |
| Stationary | 3 | 1 | 1 |

Versus no angle, the tilted tools issued different commands at tick zero, before receiving the first ball observation. Tilt of the face normal at first contact fell to 1.98° and 2.01°. The signed control got to 3.34° and 3.39°. The active response first changed a write against posture alone at tick 10. Actual peak speeds over 50 ms reached 28.7 and 28.6°/s online. Durations of 244 and 150 ticks include play after the streak of qualifying flights broke. No claim of physical safety or real-time deadlines.

**Retain coordinate translation as an experimental mechanism.** It beat all three required controls and the magnitude and posture comparisons. Continued inverse learning lost on both tilted tools and nominal. Online first diverged from frozen at ticks 24 and 56 on the changes. The result distinguishes knowledge of a persistent implement from subsequent changes to the motor. It covers one successful table launch replayed under three fixed mounts, a designed coordinate convention and separate historical players.

CL460 settings. Run `python -m scripts.continual.native_batch tool_coordinates 0 1 2` then `python -m scripts.continual.table_mount_score --translated`. Primary, 202.88 worker CPU seconds.
