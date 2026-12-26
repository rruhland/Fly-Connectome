# CL1127 · Correcting the projected return helped in simulation and hurt on the recording

[Protocol](PROTOCOL.md) · [Read-only replay](../../scripts/continual/return_track.py) · [Scoring](../../scripts/continual/return_track_score.py) · [Results](results.json) · [Tests](../../tests/test_setup_transfer.py)

From the repository root with Python 3.10+ run `python -m scripts.continual.return_track` for the published [Desk 65 extract](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65). This needs the real-bouncing commit locally. Alternatively pass a path to an optical.csv with the same fields. The tool reads a log and prints a prediction for each activation. It has no device dependencies or control output.

Use two available side-camera marks after a low. Project the horizontal velocity since that low through the time remaining according to [table curvature](../cl1104_turn_clock/README.md). Learn an offset and gain on remaining travel from completed observations at this desk. Update once a subsequent frame confirms the next low. Compare a unit-gain prior, a cold zero-gain prior, the raw projection, the latest position and [earlier activation memory](../cl1118_return_spot/README.md). All predictors see the same completed trials for scoring. The activation prediction comes earlier.

| Later mean absolute error in held ball radii | n | Activation | Latest | Projected | Cold online | Updated |
|---|---:|---:|---:|---:|---:|---:|
| Recorded Desk 65 | 7 | .91 | 1.62 | .83 | 1.00 | 1.10 |
| CL1094 | 28 | .65 | .43 | 1.10 | .37 | .33 |
| CL1096 | 22 | .69 | 1.48 | 1.44 | .58 | .52 |
| CL1124 original | 17 | .60 | .76 | 1.22 | .37 | .34 |

**The discrepancy is large on activation 54.** Raw projection was 4.42 radii to the right, correction pushed it to 6.28 and the camera saw 2.81. Recorded first error fell from 2.28 at activation to 1.07 with projection, using additional images. No update had occurred. The updated predictor beat all alternatives on later observations in simulation. On the first usable sequence per simulated setup, projection missed by .96, 1.26 and 1.15 radii on average in these three panels. Do not use this correction for control based on simulation alone.

All eight recorded activations yielded a forecast, with median 126 ms between receipt of the evidence and the observed low's frame stamp. Six led that stamp by at least 100 ms. Actual contact time and untriggered attempts are unknown. Of 32 offers per simulated panel, 32, 26 and 21 yielded scored predictions. Their median leads to physical second contact were 139, 117 and 167 ms. Only 26, 22 and 20 had at least 100 ms before that contact. These are previously observed trajectories. A better forecast does not establish better play or permission to move.

Run `python -m scripts.continual.return_track_score` to reproduce the comparison. Python CPU 1.35 s.
