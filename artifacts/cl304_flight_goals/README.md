# CL304 · Camera tracks taught feasible ball velocities, tied by gravity alone

[Protocol](PROTOCOL.md) · [Online readout](../../scripts/continual/flight_goals.py) · [Projection](../../scripts/continual/flight_goals_score.py) · [Results](results.json)

If the arm could achieve the requested velocity exactly, the public goal generator projected **84/84 targets versus 48/84** with fixed exit requests. The gravity-only approximation and even the first trajectory fit also achieved 84. Use gravity alone as a serious baseline. No evidence from this projection for preferring learned corrections or additional examples. No actual steering or new native scores in this study.

| Requested exit from estimated contact | Projected legal | Correct half A / B / C |
|---|---:|---:|
| Previous constant | 56 | 20 / 24 / 4 |
| Straight displacement divided by duration | 0 | 0 / 0 / 0 |
| Gravity | 84 | 32 / 28 / 24 |
| One usable flight | 84 | 32 / 28 / 24 |
| Sixteen | 84 | 32 / 28 / 24 |
| All | 84 | 32 / 28 / 24 |
| Shuffled | 56 | 12 / 12 / 4 |

The arm is asked to deliver the ball to ±0.32 m laterally and 0.68 m past the net in 650 ms. Online ridge updates relate observed early velocity to mean travel, time and distance over later camera samples. Every trajectory has equal weight. Of 285 usable practice trajectories, 233 were legal, with 9,633 trajectory segments in total. Shuffling assigns a different velocity label by a random permutation across trajectories. The estimator used public departure packets and award timing from CL166 with the twelve test launch IDs excluded. Including simulated truth about initial separation at evaluation gave the same 84 hits when choosing goals. The arm's pose, actual landing error and time to acquire these velocities remain untested here.

The evaluation model uses approximate drag and gravity without spin. It projects from each actual separation point on the 84 CL302 contacts. These are repeated conditions and do not constitute 84 independent trials. Run `python -m scripts.continual.flight_goals_score` under CL161 settings. Scoring used 2.73 worker CPU seconds.
