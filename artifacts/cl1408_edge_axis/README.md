# CL1408 · Why did each run end?

[Protocol](PROTOCOL.md) · [Crossings](../../scripts/continual/edge_axis.py) · [Results](results.json)

Replayed all 62 activations of [CL1399](../cl1399_next_flight/README.md) using the independent solver. A second pass recorded tangential offsets including the first missed crossing. Checked all original hits, times, radii and outgoing lateral velocities. The first impact earns no credit. Starting with the second, each consecutive powered hit requires >50 mm/s upward tool speed and ≥45 mm rise.

| 32 offers | Inactive | Below height, possibly also slow | Speed alone | Past the handle or tip | Across the width |
|---|---:|---:|---:|---:|---:|
| Repeat | 1 | 20 | 0 | 11 | 0 |
| Fresh | 1 | 26 | 0 | 5 | 0 |

Every miss was farther along the handle axis than across it. One was at the second encounter, 11 at the third, four at the fourth. The lateral offsets at these misses were 73–160 mm along the handle and at most 33 mm across the face. All were on the stronger material. The original player remained active for over four exchanges after each missed crossing. There were 5–9 side deliveries with samples and 1–8 wrist deliveries with ball marks between impacts. They may contain earlier exposures. Delivery does not establish that a correction was possible. Hidden geometry and velocity are diagnostics only.

Run `python -m scripts.continual.edge_axis`. CPU .56 s excluding builds.
