# CL883 · More speed was available but many returns were fragile

[Protocol](PROTOCOL.md) · [Search](../../scripts/continual/velocity_space.py) · [Verifier](../../scripts/continual/velocity_space_score.py) · [Results](results.json) · [Tests](../../tests/test_velocity_space.py) · [Reuse check](../cl884_motion_reuse/README.md)

On the same 24 [CL880](../cl880_racket_drive/README.md) opening shots at TT6 medium damping, a simulation teacher found 16 legal returns, up from zero with the recorded player. Six remained legal at both ±1 mm changes in incoming ball height, two in the first half and four in the second. This missed the requirement of eight with at least three per half. Do not train a policy on that basis. [CL881](../cl881_joint_practice/README.md) had one stable opening available with fewer proposals and a smaller range of movements. The relative contributions of representation and compute are unresolved.

The teacher varied position and speed separately on all five joints around the camera forecast, including changes in arrival pose. It used 4,096 proposals including initial commands and repeated incumbents. Only nominal wins received perturbation checks. A false perturbation flag after a nominal loss means untested in this record. Compare all heights in CL884. Each choice was reissued through a native feedback callback and verified by independent command replay. The scorer reconstructed sampling, bounds and chosen movements from logged costs. It did not rerun the simulator for every discarded proposal.

| Measured opening movement, first 500 ms | Original | Selected |
|---|---:|---:|
| Median active RMS joint speed, degrees/s | 124.7 | 156.1 |
| Median jerk divided by speed, 1/s² | 802.5 | 652.2 |
| Arm reversals summed over joints and launches | 36 | 67 |

All 24 pairs had readable departures. Median component changes in velocity were +.057 lateral, +.918 forward and +.170 upward m/s. The added speed came with more changes of direction despite lower normalized jerk. No smoothness, policy, streak or real-world improvement established.

Run `python -m scripts.continual.native_batch velocity_space 0 1 2 3` then `python -m scripts.continual.velocity_space_score` in a disposable checkout with CL880 dependencies. Recorded CPU 99.21 s.
