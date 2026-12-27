# CL1939 · The opening dip has no direct physical reference

All 18 archived real attempts first requested **negative** increments on shoulder, elbow and wrist pitch. On all 23 active releases in the new comparison the learned motors began with some **positive** travel. Real positive commands returning from an earlier lift cannot tell us whether the same transient applies to a dip from rest. A one-read delay limited to that unobserved movement removed successful simulated lifts, including one with and without a separate settling disturbance.

[Signed response and desk audit](../../scripts/continual/directional_response.py) · [Closed-loop actuator reissue](../../scripts/continual/directional_response_score.py) · [Public recordings](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv)

## What can be learned from the recordings?

Fit the response to each requested increment using the first ten earlier releases. Predict the eight later releases. For chronological updates, include only previously completed attempts when refitting. The nine-knot responses have a common settled gain per joint, with ridge towards [CL696](../cl696_desk_response/README.md) and the same 30 Hz timing convention as simulation. The actual recording intervals ranged from 30.74 to 35.96 ms. These known developmental traces do not establish a hardware law. Error is mean absolute deviation in encoder counts, pooling observed reads. The vertical estimate uses the local Ready tangent without flex.

| Model | Position | First five changes | Vertical error (mm) | Correct shoulder signs at change 3 |
|---|---:|---:|---:|---:|
| Zero | 11.765 | 2.317 | 14.99 | 0/8 |
| CL696 at nominal rate | 2.365 | 1.309 | 1.81 | 0/8 |
| Pooled | 2.292 | 1.059 | 1.76 | 0/8 |
| Pooled updated | 2.274 | 1.020 | 1.75 | 0/8 |
| Separate by sign | 2.052 | .840 | 1.70 | 8/8 |
| Separate updated | 2.000 | .816 | 1.70 | 8/8 |

The signed model captures a small opposite response of the shoulder on these trajectories. A simple read-index average also gets all eight signs in [CL1936](../cl1936_motor_expression/README.md). Age, posture and direction are entangled in these data. The fitted knots include counter-motion and irregular late steps. Treat them as stress cases.

## How sensitive is the acquired movement?

Fit all 18 for this second, diagnostic question. Compare a pooled arm and one allowing different negative and positive transients. In two additional arms, alter only the positive increments preceding the first negative command on each axis. Preserve the installed steady gains. These three models predict **identical trajectories on every archived physical release**. Compile the extra transient contribution into both the controller's simulated encoders and the continuous moving blade. Compare each resulting encoder series with independent Python step superposition.

Reuse 24 development drops from [CL1909](../cl1909_motion_return/README.md), including one nonactivation. Freeze the Ready history, optical schedule, expiry and nonpitch commands. Recompute issued pitch commands from current quantized encoders and acquired control. Measure powered successive rises after passive contact with the same timing floors as [CL1938](../cl1938_steady_sessions/README.md). The original rehearsal matches archived commands and grades. The broad branch shares rehearsal optics here. Neither branch sees hidden response data. These are abrupt changes after setup, not a complete simulation of Ready on the new body.

| Arm with original wave | Rehearsal lifts | Broad lifts / floor | Broad 50 mm / floor | Broad with learning frozen | Broad without wave, online |
|---|---:|---:|---:|---:|---:|
| Original | 16 | 17 / 15 | 15 / 15 | 17 | 16 |
| Pooled | 6 | 12 / 8 | 8 / 8 | 9 | 10 |
| Signed | 8 | 11 / 10 | 9 / 8 | 11 | 11 |
| Signed with delayed dip | 6 | 9 / 8 | 7 / 6 | 9 | 10 |
| Signed with earlier dip | 9 | 11 / 9 | 9 / 9 | 12 | 12 |

With the wave the signed arm lost broad openings 2, 3, 9, 15, 19 and 22 relative to the original. Adding the delay lost 8 and 21. Removing the wave still lost 21 to delay. Rehearsal went from three pairs on the original to none on the four fitted variants. Broad had no pairs anywhere. Initial downward travel projected at the third read averaged 7.64 mm for signed, 2.65 delayed and 9.26 earlier. On the signed arm broad issued / measured turns were 8 / 3, measured speed 19.9°/s, jerk per speed 436 and full post-stop travel .171°. Delay raised normalized jerk to 474, lead reduced it to 403. The apparent simplicity of these results depends on the simulated disturbance convention. [CL1937](../cl1937_rate_exchange/README.md) isolates that issue. Prioritize evidence about the initial direction in simulation. No movement or calibration sent to a physical device.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/directional_response.py) · [Tests](../../tests/test_directional_response.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.directional_response_score
.venv/bin/python -m pytest -q tests/test_directional_response.py
```
