# CL1023 · A new camera's relative delay was observable during preparation

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/camera_phase.py) · [Results](results.json)

**The estimator ordered all 12 delay pairs correctly, but overestimated every absolute age.** Across 24 simulated setups, mean absolute error was 6.60 ms vs 13.72 ms for fixed 50 ms or a shared estimate. Swapping the clock estimates within each pair gave 27.30 ms. Mean absolute error in the size of the time shift was 1.06 ms. Rigid and flexible results were 5.55 and 7.65 ms. No estimate was missing. The registered overall 6 ms target failed.

Reproduce the [CL1004](../cl1004_motion_axes/README.md) 110-tick empty movement under alternate actuator ordering, recurrent disturbances and a displaced grip. Observe the moving blade centroid from an external side camera. Randomize exposure midpoint age on either side of 50 ms, shutter, image gain, JPEG quality, phase and missing frames. Apply up to ±4 ms transport jitter around each setting. Use only the time-stamped image measurements and 30 Hz quantized encoders in the estimator. For each delay from 20 to 80 ms align encoder angles with images and project the centered pixels onto the two strongest directions of the measured joint motion. Select the shift with minimum residual. The clock is constant within one startup except for jitter. [CL1024](../cl1024_body_clock/README.md) tests using a body map to avoid conflating differences in joint timing with image delay.

Run `python -m scripts.continual.camera_phase`. 50.01 Python CPU seconds excluding Node. No release or command change.
