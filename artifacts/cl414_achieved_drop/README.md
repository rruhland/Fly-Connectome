# CL414 · The table motor ran on wrist-only releases, with no demonstrated transfer gain

[Plan](PROTOCOL.md) · [Shared policy](../../scripts/continual/achieved_motion.py) · [Wrist runs](../../scripts/continual/achieved_drop.py) · [Audit](../../scripts/continual/achieved_drop_score.py) · [Results](results.json) · [Tests](../../tests/test_achieved_motion.py)

Restore the exact model by replaying public history through all sixteen [CL413](../cl413_achieved_motion/README.md) online games. Each new seed gets an independent copy. Only the online and cold variants add drop experience. Each adds 16,560 overlapping joint and horizon labels in 120 ticks. The online commands first differ from cold at tick 3–10 and from the identical frozen model at tick 5–10. The delivered actuator reference remains private. The policy integrates a reference from its issued rates and the initial encoder angle.

The physical profiles vary gravity, mass, racket mass, drag, gain, friction, damping and delay simultaneously. The camera changes to a single gripper RGB view of a white ball. This remains an assisted test. CL316 supplies a centered starting posture, a known optical geometry, ball flight forecast and a calculated joint posture and velocity for a .14 m rise. The same CL413 inverse controller supplies the actual five joint rates. The camera, change of goal and altered physics are bundled, so this cannot isolate the effect of just one change.

| Eight first releases | Flights A / B | Full two seconds | Median first drift mm | Median first absolute rise error mm |
|---|---:|---:|---:|---:|
| After games, continuing | 20 / 24 | 8 | 14.91 | 15.36 |
| After games, frozen | 20 / 24 | 8 | 14.91 | 15.35 |
| Initial practice frozen | 20 / 24 | 8 | 14.84 | 18.45 |
| Cold online | 20 / 24 | 8 | 12.17 | 12.07 |
| CL316 fixed | 20 / 23 | 8 | 16.19 | 20.17 |

**Transfer and continued improvement both failed.** All 40 trials survived to the horizon. Earlier table learning did not beat cold on either profile and cold had smaller median errors. One flight over fixed is vulnerable to the time limit. Do not spend further comparisons on these short centered drops. A useful next benchmark needs a control that actually drops the ball and a strong comparison that demonstrably recovers it. Count active retention separately.

All trajectories passed RGB reconstruction, action reissue and independent contact verification. Minimum clearance 18.60 mm. Controller p99 4.86 ms, five calls late. With rendering p99 97.34 ms and 4,521 of 4,800 calls late under concurrent load. Simulation only. No real-time or physical claim.

Under CL161 settings run `python -m scripts.continual.native_batch achieved_drop 0 1 2 3` then `python -m scripts.continual.achieved_drop_score`. 333.20 worker CPU seconds, 150.72 s elapsed. Excludes an initial pre-action abort because the two environments' rate increments differed by one floating-point unit. The comparison accepts a 1e−15 absolute difference. Both environments retain their original rate increments.
