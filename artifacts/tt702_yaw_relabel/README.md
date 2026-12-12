# Rotate an earlier shot about the arm's measured base

**Closer examples did not raise the number of legal returns.** Among 51 oblique TT568 arrivals the median distance to the nearest optical example fell from .619 to .225 in standardized coordinates, while legal returns fell from 43 to 42. On the whole panel distance fell from .358 to .207. Stop before TT571.

| Direct readout in the isolated grader | Legal / 148 | Original legal lost | Oblique / 51 | Deep central |
|---|---:|---:|---:|---:|
| Original TT655 | 133 | 0 | 43 | 83 |
| Rotate observation only | 127 | 9 | 38 | 69 |
| Rotate observation and drive | 132 | 5 | 42 | 85 |
| Condition on achieved width alone | 134 | 2 | 44 | 80 |
| Rotate and condition on rotated width | 128 | 7 | 39 | 81 |

An independent Astra proposal used [TT413's measured pivot](../tt413_skill_transport/optical-yaw.json). Rotate horizontal ball position around the pivot and rotate velocity by the same angle. Shift the shoulder encoder, its previous reading and reference together by the angle divided by the learned yaw slope. Adding the corresponding change in feedback to the drive preserves the commanded rate on that transformed posture. Use angles of 0, ±0.1 and ±0.2 radians, retaining only one copy per donor among the 80 nearest examples. Real test observations and arms remain unchanged. A plausible synthetic example can still be inconsistent with the body at execution.

The table and opponent break rotational symmetry. To address the target change, record the final outgoing public far-side position before reversal or the end of the observation window. All 960 donors had an observation. Rotate this achieved position as well and add its signed width to the query coordinates, asking for zero width at execution. This is a relabeled task input, with no guarantee that the transformed return would be legal or induce a similar opponent reply.

Fitting and loading took 2.17 CPU seconds. Nominal scoring including prediction cost 10.98 seconds. No new native games, no live inference from future positions and no transfer promotion.

[Protocol](protocol.json) · [Results](practice.json) · [Model](bank.npz) · [Implementation](../../scripts/experimental/tt702_yaw_relabel.py)

```bash
python -m scripts.experimental.tt702_yaw_relabel design
python -m scripts.experimental.tt702_yaw_relabel practice
```
