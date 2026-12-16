# CL324 · Learning coordination saves returns and disrupts an unchanged arm

[Plan](PROTOCOL.md) · [Actor](../../scripts/continual/joint_coupling.py) · [Native changes](../../scripts/continual/joint_coupling_trials.py) · [Reissue](../../scripts/continual/joint_coupling_score.py) · [Scores](results.json)

Two pairs of commanded joint increments undergo opposite hidden rotations before joint and increment limits. These synthetic interface changes are useful for testing coordination. They do not reproduce a documented hardware fault. Each run starts at the same 40 CL310 public cues, alternating aims within three separate histories. The CL308 servo can change its direct command every tick based on its own reference. Each policy updates the map from its own first 12 pre-contact encoder transitions, including on failures, and keeps it for the next different shot. No delivered command, current hidden reference, physical label, forecast error from subsequent images, partner data or reward in the update. The CL235 practice prior estimates reference lag from quantized encoder changes. All training launch IDs excluded. No teacher in this update. The underlying cue and movement readouts retain earlier training.

| Policy | Unchanged legal / stable | Positive legal / stable | Negative legal / stable |
|---|---|---|---|
| Carried | 24 / 20 | 15 / 10 | 17 / 16 |
| Frozen | 29 / 28 | 4 / 1 | 10 / 9 |
| First shot only | 30 / 26 | 8 / 6 | 11 / 10 |
| Diagonal | 25 / 20 | 9 / 4 | 9 / 9 |
| Reversed | 21 / 18 | 2 / 1 | 4 / 4 |
| Raw encoders | 18 / 13 | 8 / 7 | 14 / 10 |
| Two-step lag | 21 / 14 | 13 / 7 | 14 / 11 |
| Last only | 29 / 21 | 7 / 3 | 14 / 12 |
| Supplied map | 29 / 28 | 29 / 28 | 29 / 28 |

On the two changes, carry gained 12 and 8 wins, displacing one in each. It beat frozen in all six groups. Initial, second, third through fifth and later wins were 0/3, 2/3, 3/9 and 10/25 on positive and 0/3, 2/3, 4/9 and 11/25 on negative. The retention criterion failed on unchanged hardware with two wins gained and seven lost. This was a separate unchanged session, not a return after a switch. Estimated maps drifted away from identity on ordinary movements. An imperfect lag readout attributes tracking error and saturation to the action transformation. Replace that inference mechanism and retest. Do not advance these weights.

The unchanged frozen decisions matched CL310 reset commands, hits, awards and stability checks. Each role's public decision and learning history was independently reissued from its own observations. 1,745 branches including ±1 mm tests, 65.99 worker CPU seconds. Updating after 12 encoder transitions took 1.38 ms p99 excluding the rate controller and perception. Under CL161 settings use `python -m scripts.continual.native_batch joint_coupling_trials 0 1 2` then `python -m scripts.continual.joint_coupling_score`.
