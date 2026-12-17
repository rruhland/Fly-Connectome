# CL426 · Visual timing was accurate but the controller accumulated impossible motion

[Protocol](PROTOCOL.md) · [Estimator and controller](../../scripts/continual/visual_sync.py) · [Native loop](../../scripts/continual/visual_sync_games.py) · [Verification](../../scripts/continual/visual_sync_score.py) · [Results](results.json) · [Tests](../../tests/test_visual_sync.py) · [Repair](../cl427_sync_limits/README.md)

The external stereo ball tracker operates at 30 Hz, updating the packet stream at 60 Hz. In addition render full left and right images every four controls. Estimate paddle center from the largest unclipped red region in each image. Triangulate using [CL055](../cl055_stereo_body/README.md) registration, fitted from earlier optical experience and the learned TT1065 body map. No native depth, external pose labels or delay in the learner. The evaluator queues the ball estimates and red region readings for six, three, zero and six controls, four starts per setting. The body and outcome receipt are current. These are simulated transport delays on the public observations, independent of wall time.

Compare a change in stereo paddle location to the same change in body-predicted location for candidate ages zero through eight. Use rounded encoders. Differences remove a fixed translation. Accumulate a log penalty on squared mismatches with a scale of 8 mm, discount .72 after appreciable motion. When the best age changes, adjust the requested rates for the new time profile. Start at age three. Carry preserves estimates and costs between games. Reset forgets both each game. Latest replaces accumulated evidence with each informative pair, retaining the previous age as a weak preference and until the next measurement. Fixed keeps three throughout. All use the same assisted cue, CL404 direct readout and earlier recovery routine.

| Role | Legal total | Zeros | Delay correct at cue | After 16 cycles |
|---|---:|---:|---:|---:|
| Carry | 3 | 13 | 15/19 | 19/19 |
| Reset | 3 | 13 | 7/19 | 19/19 |
| Fixed | 2 | 14 | 6/18 | 6/18 |
| Latest | 3 | 13 | 12/19 | 17/19 |

**Implementation failure.** The motion controller accounted for the gap between requested and issued motion every tick. Even with an unchanged age it tried to repay joint travel that limits had clipped. A comparison of the first movements to CL425 revealed a mismatch even at zero lag with the correct estimate on start index 10. The discrepancy is particularly large at the shoulder and elbow, which begin near their limits. CL427 corrects this at the source. No decision about the value of continued learning from these totals.

Every public decision was reissued, followed by independent native physics replay on all 64 games. The native witness checks joint observations, events, placements and scoring from the recorded commands. It does not render new images. The stored vision evidence consists of public tracked ball packets and normalized image coordinates. Camera and command latency remain separate concerns. Carry took .94 ms p99 for the policy, 52.52 ms p99 for the full loop with images, with 687 of 2,274 loops late. No hardware.

A related method in [Kalibr](https://github.com/ethz-asl/kalibr/blob/master/aslam_offline_calibration/kalibr/python/kalibr_imu_camera_calibration/IccSensors.py#L208-L253) aligns the magnitudes of camera and inertial angular velocities by cross-correlation to initialize clock calibration. Here the signal is the learner's own paddle displacement measured in a common frame, and the estimate is updated during movement. No Kalibr code or weights used.

With CL161 settings and `PYOPENGL_PLATFORM=egl` run `python -m scripts.continual.native_batch visual_sync_games 0 1 2 3`, then repeat for 4 5 6 7, then module `scripts.continual.visual_sync_score`. Live and replay cost 332.23 worker CPU seconds in 85.44 and 41.58 seconds elapsed respectively. The first sensing pass under real camera timing remains untested.
