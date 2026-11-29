# Full normalized command is not qualification at the stock slew limit

The centered regulation policy uses **±0.8 normalized direct joint commands**, which is **4.16 rad/s of position-reference slew** on its five playing joints. Commands reached that limit on all ten natural low-center misses and both paid controls. But when a command was at the limit, the simulated actuator was already at its own signed torque limit on **921 of 932** missed-ball joint subsamples and **324 of 327** paid-control subsamples. The observed shaft rate was different from either limit. No ±1.0 receiving policy was installed.

## Why the limits are different

- The general SO-101 plant has a 5.2 rad/s reference normalization. It accepts ±1.0 at the innermost action interface. That is a numerical command range, not a bound on achieved joint motion or proof the installation can sustainably track it. [Plant rate definition](../../scripts/experimental/tt19_so101.py) · [Actuator integration](../../scripts/experimental/tt4_arena.py)
- The long-standing **rated regulation** policy and its native rollout deliberately use ±0.8, along with the separate speed guard and signed torque envelope. The project historically distinguished full-rate solo commands and early full-slew diagnostics from this rated receiving condition. Changing only the software clamp still increases the tested reference limit from 4.16 to 5.2 rad/s, even if the physical torque envelope stays fixed. The old full-slew TT29 run exceeded the no-load shaft rate and had two CAD overlap samples, but differed in other safeguards and does not identify a causal effect of the command limit on its own. [Regulation defaults](../../scripts/experimental/tt37_opponent.py) · [Sensor-to-actuator clip](../../scripts/experimental/tt38_joint_mpc.py) · [Native rollout clip](../../scripts/experimental/tt29_rally_rollout.cpp) · [Solo and regulation distinction](../tt41_bounce/README.md) · [Full-slew and rated evidence](../tt29/rally-physics.md)
- Feetech's STS3215 1/345, 7.4 V specification gives 0.192 s per 60 degrees, or 5.454 rad/s, **with no load**. At 6 V it gives 0.238 s, or 4.400 rad/s, also unloaded. Neither is a manufacturer qualification for loaded 5.2 rad/s movement. The same 7.4 V datasheet gives distinct manufacturer locked and rated torques, 19.5 and 5 kgf·cm. The borrowed upstream simulator 3.35 N·m cap is itself a model assumption, not a measurement of the assembled hardware. The project has no loaded calibration that would justify interpreting ±1.0 as approved stock performance. [Feetech STS3215 specification, §5](https://www.feetechrc.com/Data/feetechrc/upload/file/20200611/6372749961523760249976542.pdf) · [SO-101 follower motor specification](https://huggingface.co/docs/lerobot/en/so101) · [Project assumptions](../tt29/rally-physics.md)

## Where the software rate cap was reached

The sample is the frozen TT154 source docket. It contains six touched and four untouched native failures, all within ±100 mm and below 1.0 m at the measured y = −1.53 m plane, along with one paid wing and one paid ordinary center. The untouched clock is that plane and the touched clock is the actual first near contact. The audit joins each archived issued command to its same-axis signed solver effort and effective cap, evaluated using the joint rate before the solver step. These are the every-other-substep records retained in the previous matched experiment, not independent shot counts. An action exactly at .8 does not establish how far the unsaved desired action would have exceeded the ceiling. [Frozen definitions and sources](protocol.json) · [Exact archived command and state measurements](reference.json) · [Physical source](../tt154_actuator_curriculum/README.md)

| Previous outcome and time bin | Joint samples issuing ±.8 | Also at signed torque cap | Motoring below cap while at ±.8 |
| --- | ---: | ---: | ---: |
| 10 low-center misses, earlier after far separation | 712 | 702 | 6 |
| 10 low-center misses, final 120 ms | 220 | 219 | 1 |
| 2 paid controls, earlier after far separation | 244 | 242 | 0 |
| 2 paid controls, final 120 ms | 83 | 82 | 1 |

The original controller began meaningful motion 4–5 ticks (67–83 ms) after the first control boundary following the far separation, including both ordinary controls. It reached the .8 reference bound anywhere from the first movement to six ticks later. Six low-center rim contacts alone had 148/149 at-bound joint subsamples also at their torque cap in the final 120 ms. The largest observed absolute shaft rate in that low-center final interval was below 4.0 rad/s. Both rate limits and torques matter, but these taped actions reveal little **local instantaneous motoring headroom** precisely where larger commands would be admitted. They do not prove that a substantially different history inside the same caps would do nothing.

## Would the apparently idle early ticks have been usable?

Seven predeclared releases independently replayed the complete ordinary 30 Hz stereo and 60 Hz encoder history through the early receiving window. All archived native events through that replay point matched. We compared the original first movement clock against the first fresh inward fit, the first fresh fit whose native audit was within 25 mm and 0.50 m/s, and the existing TT145 two-exposure public agreement gate. The accuracy numbers are hindsight measurements of what public images said at the time, not features an actor could read. [Bit-matched stereo and native timing receipt](public-clock.json)

| Release | First fresh fit relative to actual first motion | First fresh fit within accuracy bounds | First public two-exposure agreement |
| --- | ---: | ---: | ---: |
| 10842, low touched | 0 ticks | +2 | +4 |
| 14183, low touched | −2 | +2 | +2 |
| 8302, low touched | 0 | +2 | +2 |
| 9961, low untouched | −2 | +4 | +6 |
| 6003, low untouched | −2 | +2 | +2 |
| 15665, paid wing | 0 | +2 | +2 |
| 12985, paid center | −2 | +2 | No admission in window |

No case had a fresh fit within both error limits before or at the first meaningful command. In the four cases with a fresh fit 33 ms before that first command, the early velocity errors were 4.04–5.29 m/s. The ordinary controller is already moving before the more dependable ball-specific evidence on this sample. That leaves no demonstrated interval in which an earlier ball-specific movement can usefully spend rate headroom. It does not rule out an independently useful posture that can be chosen without a new arrival estimate. The optical audit used 10.54 CPU seconds.

**No policy or benchmark change.** The wider command setting would exceed the existing rated reference slew, is not qualified by a rated loaded motor measurement, and is not supported as a worthwhile lever by these stock receipts. Neither a higher-rate fork nor a new early action was run. The 100-return benchmark and all torque, shaft-speed screening, reference slew and geometry settings remain unchanged.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt161_reference_headroom refs
python -m scripts.experimental.tt161_reference_headroom optics
python -m pytest -q tests/test_tt161_reference_headroom.py
```
