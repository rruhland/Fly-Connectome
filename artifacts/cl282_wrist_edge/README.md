# CL282 · One gripper edge removes the viewpoint ambiguity in this test

[Protocol](PROTOCOL.md) · [Camera](../../scripts/continual/edge_views.py) · [Readout](../../scripts/continual/edge_score.py) · [Results](results.json)

Fit the plane through the viewing rays of the left outer edge alone. Use its normal in the local blade tangent plane as the image reference. This removes the discontinuous right outline observed in [CL281](../cl281_wrist_grounding/README.md). Keep the same outcome likelihoods and image association width. Use the same 52 inputs for visual experience and the same 40 separate test states as CL281. The new test changes camera perturbations independently per launch, matched across three mounts. Only the new camera perturbations are held out here.

| Reference or training | Correct of 120 after 4 / 16 / 52 inputs per mount | Neutral / 40 | Negative / 40 | Positive / 40 |
|---|---:|---:|---:|---:|
| Left jaw | 120 / 120 / 120 | 40 | 40 | 40 |
| Both edges | 104 / 104 / 106 | 34 | 40 | 32 |
| Horizontal | 66 / 63 / 73 | 29 | 22 | 22 |
| Wins only | 105 / 111 / 107 | 40 | 38 | 29 |
| Faults only | 40 / 40 / 40 | 0 | 40 | 0 |
| Symmetric tool prior | 114 / 117 / 120 | 40 | 40 | 40 |
| Shuffled associations | 69 / 0 / 40 | 40 | 0 | 0 |

The single-edge feature also recovered all 120 settings on the original camera draws. This is classification in a clean simulator with consistently colored blade and jaws. Four prior inputs per setting means twelve attempts with repeated trajectories, plus a response prior from 103 earlier examples. It does not establish four-shot acquisition from scratch, physical wrist performance or a game improvement. The wrist view reports tool appearance only. External cameras still provide the incoming ball estimate.

Run edge_views from scripts.continual with 0, 1 and 2, then edge_score under CL161 settings. Camera capture 32.17 CPU seconds, scoring 2.28 seconds.
