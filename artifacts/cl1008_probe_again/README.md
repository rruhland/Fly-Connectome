# CL1008 · Probing every time doubled the session duration

[Protocol](PROTOCOL.md) · [Continuous actuator](../../scripts/continual/probe_again.cjs) · [Session](../../scripts/continual/probe_again.py) · [Replay](../../scripts/continual/probe_again_score.py) · [Results](results.json)

**Keep the first calibration and carry evidence between attempts.** Repeating the two movement directions on each offer halved the rate of successful pairs vs reusing flight measurements. The repeated probe improved absolute alignment and reached the fourth contact more often. It also left more post-return motion.

| Method | Later pairs / 36 | Through fourth | Active hits | Mean tilt | Seconds across 4 sessions | Pairs per minute | Measured joint path |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recalibrate every time | 21 | 18 | 95 | .48° | 336 | 4.29 | 1,383° |
| CL1006 closest flight | 22 | 16 | 90 | .70° | 168 | 8.93 | 836° |
| CL1006 fixed initial estimate | 12 | 10 | 67 | 1.98° | 168 | 5.36 | 714° |

The rates and paths include the four cold starts, three pairs and 16 hits. Simulated clock from initial setup to end of tenth release in each session. Exclude the final held descent. Each repeat adds one second returning to nominal from the actual issued command and 110 cycles performing the camera measurement at 30 Hz. The actuator, blade and recent optical state persist. Delivery, supervision and processing on real hardware may cost additional time. Replayed all 44 offers and verified the original cold states, measurements, actions and outcomes.

Two gains and three losses vs closest. Matched active motion over 43.40 seconds each gave 15.51 vs 15.35 measured turns/s, 2.93 vs 2.30 rapid turns/s and median jerk/speed 743 vs 749. Increases in rapid turns exceeded tolerance. Blade motion flagged on 17 of 44 returns vs three. Worst path in the next 100 ms reached 2.97 vs 1.49 mm. Five missed launches for both. No early starts or movement on held descents. No release authorization changes.

Use CL1006 dependencies. Run `python -m scripts.continual.native_batch probe_again 0 1 2 3` and `python -m scripts.continual.probe_again_score`. Recorded Python CPU 314.92 s excluding Node.
