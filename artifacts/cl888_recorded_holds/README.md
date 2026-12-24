# CL888 · The quiet simulation hid much of the error on recorded holds

[Protocol](PROTOCOL.md) · [Scoring and simulator comparison](../../scripts/continual/recorded_holds.py) · [Evidence](results.json) · [Tests](../../tests/test_motion_prior.py) · [Public Desk 65 file](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv)

The table-initialized estimator carried between activations made **.145° mean absolute error** in peak travel, vs .160° on reset, .158° frozen, .136° starting generic with memory and .149° with earlier joint evidence rotated. It underestimated peak travel by as much as .391° vs .367° resetting. Reject the forecast for intervention. These familiar histories are an offline check of pitch encoders. No live arm, new recording, observed ball skill or safety validation.

| Same held command intervals | Mean peak ° | Mean maximum vector error vs recording ° | Table carry MAE ° | Generic carry MAE ° |
|---|---:|---:|---:|---:|
| Recorded | .259 | — | .145 | .136 |
| Quiet | .223 | .248 | .033 | .030 |
| Positive disturbance | .278 | .244 | .100 | .101 |
| Negative disturbance | .319 | .334 | .140 | .130 |

Use activations 51–58 in order, each beginning from rest. At every read produce the [CL887](../cl887_stop_forecast/README.md) forecast before the next command. Score it only while the prior target remains unchanged on all three axes. Include the encoder at the read selecting the next changed command, before that command takes effect. The first activation supplies 13 such windows. The other seven supply 59 overlapping windows with equal activation weights. Short histories contribute only observed intervals. Fixed one-interval MAE was .103° for both carried estimates. At three intervals (29 windows across six activations) it was .166° table vs .146° generic. Excluding activation 56 from scoring gave .136° vs .124° on 47 windows. Its earlier observations still contribute to subsequent memory.

Reissue the rounded 4096-count targets in the CL869 plant in native joint order. Compare at corresponding read indices. The simulation uses nominal 30 Hz, while recorded read intervals vary. Each estimator updates only from its own stream's commands and encoder readings. The simulated actuator incorporates earlier physical R7 measurements, and activation 56 informed the disturbance. Neither recorded nor simulated trajectories constitute independent confirmation.

## Direction errors hidden by peak magnitudes

For each window, compare simulated and recorded three-axis displacement vectors relative to their own starts. Inspect the time of maximum discrepancy. In a follow-up using the start of each uninterrupted hold only, 13 quiet comparisons had at least two counts of displacement magnitude on both sides at this time. Two pointed more than 90° apart. At 633.04–766.15 ms of activation 56 the recorded displacement was (−6, −3, −2) counts while the quiet simulation gave (+3, +2, +2). On 57 at 666.09–766.50 ms the corresponding vectors were (−1, −2, −2) vs (+1, +3, +3). The repeated disturbance models also missed direction on 56. Prioritize the arm's state at a reversal, including measured position relative to the held target. A change in commanded direction alone does not identify the direction of motion.

Run `python -m scripts.continual.recorded_holds` with CL887 dependencies and the pinned public Git object. Python CPU .38 s excluding Node.
