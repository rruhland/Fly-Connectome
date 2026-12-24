# CL809 · The elbow moved earlier and the wrist moved later in the same hold

[Analysis](../../scripts/continual/held_timing.cjs) · [Results and individual windows](results.json) · [Tests](../../tests/test_held_timing.py) · [Public Desk 65 log](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv)

**Both recurrent disturbances overstate travel after the last write. Both miss the observed reversal.** Even the undisturbed response sometimes gets the right total displacement at the wrong time. At +399.44, +433.11 and +466.60 ms on activation 58, the arm made these successive changes in encoder counts. Neither interval began with a write.

| Axis | Recorded steps | Undisturbed replay | Signed total in both |
|---|---|---|---|
| Elbow | −5, 0 | −3, −2 | −5 |
| Wrist flex | 0, −2 | −1, −1 | −2 |

This retrospective description follows inspection of the same seven traces. No selection gate, new trials, fit, policy change or physical intervention. Use R8 activations 51–55, 57 and 58. The ten earlier R7 activations supplied the [CL696 response](../cl696_desk_response/README.md) and 56 supplied the [CL729 disturbance](../cl729_recorded_motion/README.md). Use [CL784](../cl784_hold_coverage/README.md)'s replay with the native axis order. Score each fixed model throughout. No choice of model by event.

## Following the commands through a hold

Round each target and each encoder position to 360/4096° counts before differencing. Reissue the pitch commands from rest with the normalized curves, fixed 30 Hz simulation and 7 + 25 ms delay. Add zero, one or [recurring](../cl753_repeat_settling/README.md) disturbances of either initial sign. Use actual read times for hold age. Each read precedes the command selected there. The following interval is held when all three pitch targets match the preceding row. The first interval and intervals starting on a target change count as changed. A retained profile without a write is one kind of hold.

The seven traces have 168 intervals, each with three pitch axes. A material increment has magnitude ≥2 counts. Of 180 held joint intervals, 28 had material movement. A miss is a smaller modeled step on one of those 28. Opposite counts material steps with wrong sign. False alarms are modeled material steps on the other 152. Path sums absolute increments. Error sums absolute differences of signed increments.

| Fixed response | Held path | Held error | Misses | Opposite | False alarms | Final path | Final false alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recorded | 149 | — | — | — | — | 43 | — |
| Quiet | 156 | 131 | 5 | 1 | 12 | 54 | 6 |
| Single + | 175 | 150 | 6 | 2 | 20 | 54 | 6 |
| Single − | 174 | 145 | 9 | 0 | 14 | 54 | 6 |
| Recurrent + | 204 | 167 | 5 | 2 | 30 | 73 | 15 |
| Recurrent − | 181 | 152 | 9 | 0 | 16 | 65 | 8 |

The final window begins at the read **selecting** the last logged write and runs through the last completed read. It can include a changed target and motion before acknowledgement. It contains 69 joint intervals with ten material movements and 59 smaller ones. Activation 55 ends on its last write and contributes no interval. Among all holds without writes, 19 of 78 joint intervals had material motion. The results include changed targets, per-activation totals and all six trajectories' scores separately.

- All 28 material steps on held targets began less than 100 ms after the read selecting the latest pitch change. On 75 later joint intervals, quiet missed some small travel (10 counts vs 19 recorded). Recurrent + and − produced 28 and 30 counts with five false alarms each.
- Count a reversal when successive material changes in one axis have opposite signs within one hold, skipping smaller changes. On 51 from +233.43 through +300.10 ms, shoulder motion was −4, +2. Quiet gave −2, −1 and recurrent + and − gave −3, −3 and −1, 0. Each recurrent model produced one reversal elsewhere, on 51 shoulder at +900.46 ms or 53 elbow at +933.50 ms respectively. Times identify the start of the reversing interval.
- The recurring model triggered 12 times on shoulder target holds or reversals. At all seven first triggers the previous target was 9–19 counts below the current reading. Only two incoming encoder changes reached two counts in the preceding command direction. A command change gives weak evidence of the instant of physical settling.

## How often does two-interval displacement hide timing?

Use every overlapping pair of adjacent intervals on a single axis within an activation. Of 483 windows, 213 have at least one material recorded increment. Quiet matched the signed sum exactly in 114 windows, 34 of them material. For those 34, compare both increments. **Later** means strictly smaller recorded magnitude on the first and strictly larger on the second. **Earlier** is the converse. Same requires both signed increments to match. Other covers remaining redistributions, including changes of sign. These categories describe sampled motion and do not identify a response delay.

| Quiet comparison | Windows | Material | Material with exact sum | Same | Later | Earlier | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 483 | 213 | 34 | 9 | 9 | 14 | 2 |
| Second interval held | 180 | 47 | 12 | 3 | 3 | 5 | 1 |
| Both intervals held | 120 | 14 | 5 | 1 | 1 | 3 | 0 |

The nine later windows span five activations. Those ending on a hold were 53 shoulder (0, +4 vs +2, +2), 58 elbow (0, +3 vs +1, +2) and the wrist above. In 53 the same +4 also starts an earlier window (+4, 0 vs +2, +2). Windows and axes are dependent. The [results](results.json) list all 34 qualifying quiet windows, both write flags, timestamps and counts for each replay's own matching subset. Exact matches condition on a favorable outcome. Most material windows differ in total displacement too.

A useful next stress is to shift a bounded part of one axis's motion into the next exchange, preserving two-exchange displacement on unchanged commands. Compare with quiet and both recurrent signs. Vary axes independently, drive the physical pose and encoders together and score signed timing alongside actual strikes. This proposal has not been tested. The public logs omit pan, roll, unobserved motion between reads and full recovery. They cannot establish an actuator mechanism, vibration frequency, safety or successful bouncing.

## Reproduce

From the repository root with the pinned public Git object and CL775 environment, run the following. Report generation and three tests took about 2.91 CPU seconds including startup, excluding prior exploratory inspection. Node v24.19.0, Python 3.12.14.

```sh
node scripts/continual/held_timing.cjs | diff - artifacts/cl809_held_timing/results.json
.venv/bin/python -m pytest -q tests/test_held_timing.py
```
