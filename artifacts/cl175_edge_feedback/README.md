# CL175 · A visible ball departure can still give bad feedback

[Plan](PROTOCOL.md) · [Observation checks and replay](../../scripts/continual/edge_feedback.py) · [Results](results.json)

The fifth outgoing packet measures motion reliably under the original table conditions. Inferring tool roll from it requires a stronger assumption about the collision. Near the rim, the impulse need not be perpendicular to the face. Flag observations where the projected contact lies beyond the nominal 76 mm disk or the absolute impulse direction component along the estimated handle exceeds .10. Both checks use the learned arm model, camera and encoder measurements. True mount angles are evaluator labels only.

| Accepted CL166 writes | Errors over .06 rad | Remaining within .06 | Mean absolute error, rad |
|---|---:|---:|---:|
| All readable | 9 | 291 | .0091 |
| Inside disk | 3 | 284 | .0062 |
| Small handle component | 4 | 289 | .0070 |
| Both conditions | 2 | 283 | .0059 |
| Optical entry required | 8 | 274 | .0090 |
| Wins alone | 2 | 244 | .0063 |

Both conditions retained 45/47 useful measurements from faults and removed five of seven large fault errors. Missing observations on 122 of 422 shots remain missing. All nine large errors were on neutral grips. On the 64 CL169 games with rotated grips (16 independent starts, four alternatives each), 97 of 138 strokes were readable and **none** produced large errors. The combined check discarded two useful observations there. The second archive could not establish sensitivity. No test passed the two-archive requirement.

In an explanatory CL174 replay either individual test corrected the same bad write on 5743. Restoration of the normal camera went from 9 openings and 15 total returns to 10 and 16 in one order, and 11 and 16 to 12 and 17 in the other. Both prevented the same displacement on 13739. Wins alone also prevented it. The geometry checks did not change the primary schedules' opening counts or totals. The design was motivated by this specific loss. This diagnostic cannot establish a general behavioral benefit.

Run python -m scripts.continual.edge_feedback with PYTHONPATH=.:src. The audit and analytic replays used 11.47 CPU seconds after loading the CL166 archive.
