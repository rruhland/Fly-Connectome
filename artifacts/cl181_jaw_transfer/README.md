# CL181 · Learning a wrist correction across different camera angles

[Plan](PROTOCOL.md) · [Render](../../scripts/continual/jaw_views.py) · [Memory](../../scripts/continual/jaw_transfer.py) · [Evaluation](../../scripts/continual/jaw_score.py) · [Scores](results.json)

The two outer edges of the yellow gripper provide a reference for how the camera moved. Fit a plane through each edge and the optical origin. Subtract the normals measured on a nominal image. Learn a six-coefficient linear correction to the CL141 blade-angle readout, minimizing squared error against estimates of grip rotation from the first stroke's observed change in ball velocity. The correction vanishes when the edge features exactly match the anchor. A separate geometric control rotates the blade rays into the frame of the two observed planes before using CL141. The learner uses the public wrist image and fifth-packet outcome only. The simulation grip grades predictions.

Every start had a different continuous pose. Mean absolute angular errors in radians before receiving feedback on starts 9–16 were

| Method | A | B |
|---|---:|---:|
| Carry corrections | .0325 | .0111 |
| Withhold all feedback on the scored grip | .0387 | .0090 |
| Reset every four | .0765 | .0488 |
| Wins only | .0401 | .0131 |
| Faults only | .0352 | .0416 |
| Median of 32 shuffles | .1012 | .0785 |
| Last per view or frozen | .0718 | .0653 |
| Global last | .0960 | .0933 |
| Geometry | .0485 | .0440 |

The two schedules share the same 16 CL167 histories with uncompensated strokes. All images gave usable edges. One opening provided no impulse reading. The first four errors averaged .0268 and .0514. On the four nominal CL141 probes, error stayed at .00686 by construction. A single fault update helped on the next distinct grip in only one of five cases in A and four of five in B. Winning updates helped on five and six of nine respectively. The aggregate screen passed. This measures sensory transfer on clean rendered colors, without a change of behavior. See [CL182](../cl182_jaw_games/README.md) for action-dependent feedback and [CL183](../cl183_fresh_jaws/README.md) for replication.

Rebuild with `python -m scripts.continual.jaw_score` from the project environment. The jaw_views module accepts slots 0–3 for optional rendering. CPU time was 15.24 seconds excluding imports.
