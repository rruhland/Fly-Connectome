# CL1005 · The first drop improved after observing movement

[Protocol](PROTOCOL.md) · [Setup](../../scripts/continual/motion_start.py) · [Encoder map](../../scripts/continual/motion_start.cjs) · [Replay](../../scripts/continual/motion_start_score.py) · [Results](results.json)

**Eight of 12 first drops reached two consecutive active hits, versus three with the same preparation but ignoring its measurement.** Six reached three active hits versus zero. A simpler opposing motion tied the pair count. Using only the first image yielded six pairs. The advantage over either of these stronger controls fell short of three. All four methods missed the same three releases. No pair gave credit for the initial passive contact.

| Before first play | Mean absolute tilt at presentation | Pairs / 12 | Through fourth | Active hits | Median longest active run | Open at 2 s |
|---|---:|---:|---:|---:|---:|---:|
| Both learned directions | .59° | 8 | 6 | 32 | 2.5 | 4 |
| Same motion, ignore views | 1.62° | 3 | 0 | 11 | 1 | 0 |
| Same motion, first view | 1.30° | 6 | 2 | 17 | 1.5 | 0 |
| Leading direction and reverse | .62° | 8 | 5 | 28 | 2 | 3 |

The visual calibration added six pairs and displaced one vs ignoring views. Removing the best of four groups left three extra. After removing the best single hit gain, 16 extra hits remained. Versus static it added three pairs and lost one, with 10 extra hits after removing the largest gain. Both controls retained the pair on 100506 that both moving estimates lost. Each moving estimate scored four pairs of six on each rebound setting and won exactly the same eight releases.

## What was transferred

The [CL1004](../cl1004_motion_axes/README.md) motion directions came from observed effects of desk-scaled table commands. Apply them once in cleared space and use three sets of five external images and rounded encoders for the CL1003 pinhole estimator. It assumes nominal arm geometry. No prior drop in the new setup. The return begins at the actual prior command and includes drive lag, residual movement and flexible blade state. The two cameras then feed [CL998](../cl998_session_play/README.md)'s direct player. The motion directions and prior bounce controller are fixed across trials, with within-drop adaptation. This is pre-play calibration in a new setup. A table-only skill transfer or continual improvement over multiple drops would require different controls.

## Readiness and smoothness

- Setup costs 3.67 s of empty motion, another third of a second idle, one second returning and half a second of ball presentation. The simulation assumes supervisory clearance and an initial reference posture. Image processing and model fitting time are outside this clock. No real-time guarantee.
- No calibration images missing. Releases 100510, 100511 and 100515 never triggered. No early writes or authorizations on four held descents per role. [Previous false starts](../cl990_descent_shape/README.md) remain relevant.
- Post-return blade flags on 100513 and 100515 plus held 100504 and 100512 for the learned directions. Worst travel in the following 100 ms was 2.96 mm vs 1.43 ignoring the estimate, 1.48 static and 2.30 opposing. Across five common post-play holds, actuator replay needed extra time to observe the full stop on three with learned directions, zero ignoring views, one static and two opposing. No physical use.
- During matched active play vs ignoring views, measured turns/s 12.99 vs 12.86 and median jerk/speed 642 vs 625 over 7.70 s. Rapid turns/s increased from .91 to 1.30. Versus static, 13.29 vs 13.71 turns/s, 695 vs 673 jerk/speed and 2.04 vs 1.39 rapid turns/s over 9.33 s. Versus opposing, 15.38 vs 16.06 turns/s, 674 vs 671 jerk/speed and 2.49 vs 3.47 rapid turns/s over 13.27 s. The prespecified total turns and jerk checks pass. The rapid turn increases and residual vibration still need work.

With CL998 dependencies run `python -m scripts.continual.native_batch motion_start 0 1 2 3` and `python -m scripts.continual.motion_start_score`. Recreated all 64 starts, including the prior actuator trajectory, images, encoder estimates and commands. Checked the three matched preparations for exact equality. Recorded Python CPU 302.79 s excluding Node.
