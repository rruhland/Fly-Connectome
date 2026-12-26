# CL1328 · How much does the first dip cost?

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/low_starts.py) · [Starts](starts.json) · [Search](../../scripts/continual/low_energy.py) · [Results](results.json)

**Holding the arm still through the first contact added less than 1 mm to the median compared with keeping the original opening and optimizing from that same tick.** Freeing movement from the initial release decision helped more. No branch achieved 45 mm rise on the weak .50 surface. This search provides evidence about the simulated conditions and cannot prove a physical ceiling.

Replay the two updating players in [CL1327](../cl1327_uncertain_drop/README.md). The fast fork reproduced 719 contacts on the 64 original trajectories and two edits per trajectory to within 2.1e−13. Run separate teacher searches on the same 16 lower rebounds per player. The teacher can see the actual physical response. The first optical revision arrived at or after second contact on seven original and five newer starts.

| First editable pitch command | Original median rise, mm | Newer median rise, mm | Original median lift speed, mm/s |
|---|---:|---:|---:|
| No change | 24.4 | 24.5 | 152 |
| First optical revision | 25.3 | 25.4 | 152 |
| After true first contact | 29.1 | 29.4 | 199 |
| Same tick after holding still | 29.9 | 29.8 | 220 |
| Activation | 33.2 | 33.1 | 242 |
| Activation with all five joints | 34.3 | 33.8 | 237 |

Maximum second rise 41.9 mm. Keep reference and increment limits, observed start and original time to freeze. Search 14 populations of 72 velocity perturbations, allowing the position at freeze to change. The hold control fixes all joints through the first collision then restores recorded pan and roll. No win on reissuing selected movements after shifting the ball ±10 ms along its fall, blending 26% previous response into each transient knot, reversing the shoulder disturbance or halving tool deflection. These sensitivity checks leave the recorded permission and camera history in place. Moving the earliest ball forward may place it beyond the contact plane.

Run `python -m scripts.continual.low_starts` and `python -m scripts.continual.low_energy`. Reported capture 87.24 CPU s including cumulative worker child usage, which can double count a reused worker's earlier child. Final search 16.13 CPU s excluding compilation. An earlier identical search spent another 21.57 s before renaming a duplicated output key.
