# CL1326 · Which rebounds should we train for?

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/apparent_bounce.py) · [Validation](../../scripts/continual/apparent_bounce_score.py) · [Results](results.json) · [Tests](../../tests/test_relay_lift.py)

**Include weaker rebounds.** On eight public [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) records the motion-adjusted estimate had median .587. Three stayed below the .65 split under every combination tested. The other five crossed the split. This does not determine the ball's actual restitution.

| Activation | Moving face | Fixed plane | Moving face sensitivity |
|---|---:|---:|---:|
| 51 | .470 | .468 | .351–.613 |
| 52 | .622 | .667 | .515–.796 |
| 53 | .599 | .678 | .516–.756 |
| 54 | .650 | .682 | .569–.741 |
| 55 | .411 | .353 | .257–.524 |
| 56 | .508 | .510 | .373–.646 |
| 57 | .579 | .536 | .442–.679 |
| 58 | .594 | .645 | .501–.741 |

Use the largest observed vertical gap in the last 100 ms through activation times a 20 mm radius, less 26 mm clearance and the estimated encoder lift to the first observed low. Assume free fall from rest over that distance. Infer rebound speed as half the gravitational velocity gain between the two lows plus the average face velocity. Compare the two speeds relative to the face near the first low. Estimate velocity over ±33 ms with a nominal 40 ms image delay. Sensitivity ranges vary timing, delay and clearance jointly. They do not cover all possible blur, speed at release, height scale, flex, spin, out-of-plane motion or false detections. These are retrospective estimates requiring confirmation of both lows.

**The simpler fixed plane made fewer simulation errors.** Across 96 CL1293, CL1296 and CL1321 releases, 86 had a measurable pair. Fixed plane classified 83 correctly at the .65 split with median absolute error .031. Motion compensation scored 79 with error .043. It identified all 27 stronger measurable rebounds but overestimated seven weaker ones. Of 86 estimates, 57 crossed the split over the uncertainty sweep. The simulated player often dips where the real one rises, so the errors may differ on hardware. Keep uncertainty in training. Use neither estimate as an authorization signal.

Run `python -m scripts.continual.apparent_bounce_score` with the public Git object available. CPU 2.85 s.
