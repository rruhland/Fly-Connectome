# CL1329 · One learned readout for three different joints

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/joint_energy.py) · [Weights](fit.json) · [Screen](../../scripts/continual/joint_energy_score.py) · [Results](results.json) · [Tests](../../tests/test_joint_energy.py)

**The correct joint association gained 17 powered returns over pooling.** Changing only the association between the shoulder and elbow lost 56 of 99 successes. Fixing the optical prior at .55 scored one more success than supplying an estimate. This test isolates whether the readout uses joint knowledge. The [next study](../cl1330_energy_play/README.md) checks complete play.

One learned scalar function predicts each pitch increment. The function sees the response over the first three intervals of a joint's learned impulse model, upcoming flight timing, measured approach speed, earlier optical estimate, prepared position, previous position and increment, and average position across pitch axes. It has no joint label. Permuting the inputs permutes the requests. Forecast time uses .57 as a common reference so a bad previous estimate cannot shift both the timing and the motor features. Response and forecast are taken at the opening. This is an acquired bounce skill with a table-derived gravity model and prior joint knowledge. It also uses task-specific timing, training reward and control structure.

Train on CL1327 original starts with changed restitution, uncertain history and timing noise. Select feedback weights by ranking sampled populations on second rise, speed, powered hit, contact radius and smoothness. Score includes contributions below the success threshold. The simulator supplies training outcomes only.

Score the CL1321 starts with both .54 and .61 response under both .54 and .61 optical estimates. Same commanded side motion, preparation and expiry as the saved history. Hold pitch after the opening. The 128 evaluations reuse 32 starts.

| Pitch motor | .54 / 64 | .61 / 64 | Total / 128 | Mean rise, mm |
|---|---:|---:|---:|---:|
| Shared, observed association | 37 | 62 | 99 | 58.4 |
| Swap shoulder and elbow response | 4 | 39 | 43 | 40.6 |
| Pool responses | 26 | 56 | 82 | 52.2 |
| Shared, fixed optical estimate | 38 | 62 | 100 | 58.5 |
| Previous short readout alone | 28 | 60 | 88 | 54.0 |
| Previous short mixed with saved requests | 22 | 57 | 79 | 51.5 |

Mixed uses the archived requests as a proxy for the other readout. It cannot recreate closed-loop CL1296. Original optical history, not counterfactual updates, underlies every start. No new hardware or qualification.

Run `python -m scripts.continual.joint_energy` then `python -m scripts.continual.joint_energy_score`. Python CPU 13.16 and .83 s.
