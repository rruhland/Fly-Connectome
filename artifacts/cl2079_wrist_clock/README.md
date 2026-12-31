# CL2079 · How much wrist motion can the recordings support?

**Keep this simulator as a stress test only.** On eight later real activations the fitted arm reduced the error in motion after target turns by 16% against the historical signed curve. It missed every abrupt shoulder reversal and understated movement outside the start-to-end range during holds. It failed the [registered test](PROTOCOL.md). Retain the earlier comparators, real settling challenges and separate blade models. No new movement policy, device settings or physical trials.

**100 Hz can describe the simulation clock.** The 205 completed R8 status-through-acknowledgement times were 18.370 ms median, 19.352 p95, 21.868 p99 and 22.072 worst. All exceed 10 ms, eight exceed 20 ms and none exceed 25 ms. These are sums along each recorded exchange, including retained profiles. Two terminal interruptions are outside this sample. A 40 Hz experiment is plausible in simulation but has little margin for stalls. Preserve the actual 30 Hz measurement clock, irregular delivery and existing deadlines in the primary comparison. A faster integration grid supplies no extra real feedback.

[Header](../../scripts/continual/wrist_clock79.hpp) · [Python](../../scripts/continual/wrist_clock79.py) · [Fit](../../scripts/continual/wrist_clock79_fit.py) · [Audit](../../scripts/continual/wrist_clock79_score.py) · [Validation](validation.json) · [Synthetic probes](probes.json) · [Tests](../../tests/test_wrist_clock79.py)

## What transfers from the other SO-101

[FelixW1020 reports](https://github.com/FelixW1020/so101-ball-balance/blob/958fc697e3af354c5699354dfa547c72b1baa4a7/README.md) 18 of 62 reaching ten over six rounds. The [longest sequence](https://github.com/FelixW1020/so101-ball-balance/blob/958fc697e3af354c5699354dfa547c72b1baa4a7/NOTEBOOK.md#L542-L567) was 212 over 45.8 s with 5–6 cm hops, supported by phone audio according to the author. Different grip, camera, exposure, selected wrist stiffness and an explicit three-hit planner. No independent verification here.

* The [5° flicks and failed first swings](https://github.com/FelixW1020/so101-ball-balance/blob/958fc697e3af354c5699354dfa547c72b1baa4a7/NOTEBOOK.md#L224-L244) give about 93–97 ms to half displacement in flex versus 108–113 ms in roll. The reported turn lag of 60–80 ms belongs to moving corrections. Their [later interpretation](https://github.com/FelixW1020/so101-ball-balance/blob/958fc697e3af354c5699354dfa547c72b1baa4a7/NOTEBOOK.md#L266-L270) retained an acceleration cap despite the earlier null result. Their [model description](https://github.com/FelixW1020/so101-ball-balance/blob/958fc697e3af354c5699354dfa547c72b1baa4a7/wrist_model.py#L1-L24) treats flex as summed pitch. A fitted 6 ms input delay and 26 ms lag therefore cannot be assigned to our wrist encoder.
* [Different stiffness trials](https://github.com/FelixW1020/so101-ball-balance/blob/958fc697e3af354c5699354dfa547c72b1baa4a7/NOTEBOOK.md#L299-L305) report 85% travel in 148, 123 and 96 ms and overshoot of 5, 9 and 10% at 32, 48 and 64. The long run used 64. [Optical measurements](https://github.com/FelixW1020/so101-ball-balance/blob/958fc697e3af354c5699354dfa547c72b1baa4a7/NOTEBOOK.md#L307-L343) found non-encoder motion around 3–3.8 Hz. Do not assign those values to our feedback or infer that the blade stopped when the encoder did.
* Carry the questions about prior velocity, reversal and hidden motion into simulation. The simulator below uses no code or numerical actuator settings from that source. The stress frequency alone uses the reported hit rate. GitHub blobs for README, notebook and model respectively are `527a64cf47f1990d1dde08fd0f95296df0ea09be`, `e756e6fbb25d147d843342dca51f17ac47dd91e4`, `38811375752538047a180b739036245b1b9783ff`.

## Fixed targets on this arm

The public [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) data contain 413 completed reads across 18 activations. Fit 41–50. Freeze through 51–58 with zero relative initial position and velocity. Advance at the observed times with the previous target through acknowledgement, then the new absolute target. Relative encoder counts at subsequent reads are evaluation labels only. These records have been inspected by many prior studies. No fresh physical validation.

The pitch spring uses a signed displacement outside a deadband with asymmetric load bias, viscous damping and bounded acceleration and speed. The elbow acts independently. Its simulated acceleration can drive shoulder and wrist. This permits an opposite initial shoulder movement without prescribing its sign. The first-order control omits velocity memory and reaction. Each fit minimizes soft L1 error in positions and changes with weak parameter regularization. Six of 78 bounded searches hit the 80-evaluation budget, including the selected wrist fit. The shoulder delay, gain and bias approach fit limits. The coefficients are effective responses, and distinct mechanics can produce similar trajectories.

Mean absolute error in counts. The last five columns measure increments. First covers the first five per axis. Hold requires all pitch targets unchanged, with or without a write. Turn covers up to three reads after a target increment opposite the previous nonzero increment on that axis. Overlaps count once. Loaded requires an observed incoming change of at least two counts opposite the new increment. This description of the preceding motion measures neither torque nor payload.

| Model | Position | All | First | Hold | Turn | Loaded |
|---|---:|---:|---:|---:|---:|---:|
| [CL1939](../cl1939_directional_response/README.md) pooled | 2.292 | 1.033 | 1.059 | .762 | 1.152 | 1.103 |
| CL1939 signed | 2.052 | 1.029 | .840 | .753 | 1.237 | 1.116 |
| Refitted first order | 2.186 | .988 | .939 | .784 | 1.136 | 1.105 |
| Uncoupled second order | 2.139 | .961 | .842 | .743 | 1.111 | 1.085 |
| Coupled second order | 2.092 | .935 | .847 | .735 | 1.038 | 1.042 |

* Against signed, seven of eight turn errors improved, one worsened. Removing the best case left a .179-count advantage. Wrist turns improved 1.168 to .704 on 65 increments. Loaded wrist improved 1.184 to .565 on 15. Loaded shoulder worsened 1.474 to 1.758 on 20. First-five errors fell on five activations but rose on three. Hold errors fell on four and rose on four, losing the aggregate gain without 53. With no write they worsened .878 to .898 on 37 intervals.
* Among 24 wrist target turns, only eight reached a two-count motion in the new direction before another command turn or end of data. Median on those eight was 133 ms from the selecting read. One of five loaded turns resolved. These censored intervals cannot identify a general delay.
* Over 72 unchanged intervals, measured travel totaled 67, 60, 45 counts on shoulder, elbow and wrist, vs 57.5, 50.3, 47.5 continuous predicted at read times. Largest excursions outside each hold's endpoints were 4, 2, 1 vs .275, .324, .011. In 56 the last hold traveled 11 shoulder counts vs 4.17 predicted. Rounded predictions missed all six consecutive opposite changes of at least two counts from [CL849](../cl849_shoulder_exposure/README.md) and added two false events. At three counts there are zero real events. Do not use this to certify settling.
* Omitting one training attempt at a time produced 90th percentile position residuals of 5.28, 3.34 and 3.68 counts. Those radii covered 82%, 94% and 76% later. The min–max envelope of ten such fits covered only 12%, 26% and 20%. Do not treat the alternative fits as limits on physical behavior.

## Stress cases beyond the recordings

All 18 initial requests are negative. Earlier wrist targets range from −44 to +7 counts, later −29 to +6. A synthetic +20 count change takes 93 ms to move ten counts from rest, 99 ms when returning to zero after a −20 target held for 500 ms, and 155 ms after only 100 ms at −20. That last wrist still moved at −17.6°/s before reversal and continued another 5.73 counts away. Omitting single training activations gave 144–178 ms and 4.05–6.14 counts. These elapsed times start at simulated receipt. The isolated ±57-count step, approximately 5°, reached halfway in 123 ms. All are extrapolations.

Two variants match every archived simulated position exactly. Delaying the first positive start by 25 ms moves the synthetic +20 half time to 118 ms. Coalescing target changes for 20 ms leaves 30 and 40 Hz probes unchanged but shifts predicted wrist position up to 3.19 counts at 100 Hz. The probe samples a 4.6 Hz sinusoid rounded to whole counts with amplitude 20, then retains the last target for 500 ms. At 100 Hz predicted retained travel was 28.0 vs 30.1 counts. Across omission fits it ranged 14.5–30.9. Different update rates end on different targets. Within-rate comparisons only. The file's `lag_ms` is a signed principal phase modulo the 217.4 ms cycle, so −98.6 ms is equivalent to 118.8 ms. It is not onset latency.

## Using the simulator

[Body arrays](bodies.json) give the 27 doubles of `wrist79::Body` in header order. Construct one `wrist79::Clock{}` per trajectory with neutral offsets. Keep one body fixed. Call `clock.step(body, pitch, seconds)` with three absolute reference offsets in shoulder, elbow, wrist-flex order. Negative generally lifts here. Repeat the same values during holds. Return values are continuous offsets for kinematics. Quantize and delay for encoder observations. Never expose velocity, model identity or internal state to a learner. Do not add a second encoder settling wave. Keep blade flex separate. Example in Python

```python
from scripts.continual.wrist_clock79 import Clock, bodies
arm = Clock(bodies()["coupled"])
q = arm.step([0, 0, -16], .010)
q = arm.step([0, 0, -16], .023)
```

The 1 ms integration grid latches changes at the next boundary. Intermediate queries use constant-acceleration interpolation. Guards accept up to 5 s and ±512 counts per call for numerical testing only. The separate speed cap uses 100°/s as a simulation assumption. There are no device limits or commands here. A warm batch replay on one CPU took about 0.041 CPU s for 100,000 successive 10 ms updates, median of five, one wrist sinusoid at 4.6 Hz with 20-count amplitude. Excludes compiler, observer, policy, physics outside pitch and logging.

## Reproduction

Start at the repository root with the pinned public git object present. Python 3.12.14, NumPy 2.5.4, SciPy 1.18.1, Debian g++ 14.2.0. Each module compares pre-existing outputs byte for byte or creates missing results. Compilers or solvers can differ in their final decimals.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 1 .venv/bin/python -m scripts.continual.wrist_clock79_fit
taskset -c 1 .venv/bin/python -m scripts.continual.wrist_clock79_score
taskset -c 1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_wrist_clock79.py
sha256sum -c artifacts/cl2079_wrist_clock/files.sha256
```

Nine tests pass, including an independent integration of activation 56 checked within the analytical interpolation bound. Fit and validation ran twice for 12.896 total parent-process CPU seconds, excluding compilation, exploratory inspection, tests and timing probe. [Decision](decision.csv) · [Checksums](files.sha256).
