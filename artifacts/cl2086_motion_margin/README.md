# CL2086 · Which repeated movements can replenish a vertical hop?

**Keep 8/4 as the simulation reference. Test 8/8 separately in learning.** The larger change in rate supported sustained vertical returns on more simulated blades, including one case at apparent restitution .60. It demanded much more repeated motion than observed on the desk. Two fits of the arm exceeded 35°/s on the still larger historical envelope. No candidate met the [condition for changing the default](PROTOCOL.md). No settings changed, no live movement, planner or deployed stroke.

## Repeated lift

[CL2083](../cl2083_lift_budget/README.md) solved a discrete linear projection. Here 60,000 numerical probes include fractional periods, third harmonics, phase differences between joints and a finite approach. Reference displacement stays within 34 counts per pitch axis. An 8/4 limit allows an eight-count increment at 30 Hz and at most four counts change in that increment. One count spans 360°/4096. Only a speed diagnostic uses the best impact phase. No phase or movement sequence is sent to a controller.

The table shows the best smooth case per envelope with an offset mean so all pitch requests fit inside the combined recorded extrema. Require ±10 ms of upward center velocity through every repeated phase of each model, inclination within 3° there, sampled joint speed ≤35°/s and the measured jerk criteria below. Select by the weaker rigid response of [CL2019](../cl2019_receipt_court/README.md) and [CL2079](../cl2079_wrist_clock/README.md), allowing different impact phases. Lower required restitution means more available speed.

| Limits | Period in reads | Speed m/s | Required restitution | Worst across four added blades and both arms | Worst 500 ms held travel in counts |
|---|---:|---:|---:|---:|---:|
| Practice 8/4 | 9 | .146 | .819 | .885 | 42 |
| Change 8/8 | 8 | .177 | .762 | .870 | 57 |
| Historical maxima per axis | 8 | .203 | .731 | .852 | 66 |
| Extrapolated 13/13 | 8 | .178 | .761 | .825 | 58 |

The zero-centered alternatives required .816, .774, .730 and .759. These selected movements went beyond the recorded positive extrema. Best fractional periods on the offset set needed .845, .793, .789 and .792. Sharing one phase across both rigid responses changed the four offset thresholds by at most .0003 when reselecting the movement. Without the speed, tilt or smoothness checks 13/13 reached .652. Larger envelopes contain the smaller choices. This search takes only the largest feasible half-count amplitude per waveform and axis, so a higher ceiling need not improve its reported result. No global exclusion follows.

**A bound with changing heights.** For equal-height vertical flight with period T, required upward paddle speed is gT(1−e)/(2(1+e)). More generally let a and b be the vectors of outgoing upward and incoming downward ball speeds across a closed sequence. With gravity alone, squared-speed changes over flights telescope, so their Euclidean norms are equal. For upward surface speeds u, the vertical impact law gives a = e b + (1+e)u. By the triangle inequality, RMS positive surface speed at impacts must reach at least √(2gH)(1−e)/(1+e) if every hop rises at least H. Replacing e by a uniform upper bound also works for speed-dependent restitution. For 45 mm at .60, .65, .70 and .75 the minima are .235, .199, .166 and .134 m/s. This does not apply to short runs borrowing energy from a higher first release.

Alternating flight lengths through ±15 ms, accounting for the measured simulated difference in successive contact heights, did not lower any selected threshold. The selected periods are integers, so the equal-spacing option nearly repeats the height already. Arbitrary coordination across several different flights remains open.

## Follow the ball after the first impact

The [additional vertical diagnostic](FLIGHTS.md) gives the ball a descending speed gT/2 at the first assisted intersection. Sample initial phase at every 600 Hz half-slot. Resolve subsequent ballistic intersections against the moving center without readjustment, using piecewise linear interpolation and an exact quadratic root. Require speed above .05 m/s and simultaneous 45 mm rise and gap at the same sampled point on each flight. Stop counting at 24. Cross the two arm models and rigid plus four prior blade responses. Each cell counts combinations out of ten for which *some* phase lasted 24 under all nine combinations of initial timing shift −10, 0 or 10 ms and initial speed shift −.03, 0 or .03 m/s.

| Offset envelope | e=.60 | .65 | .70 | .75 |
|---|---:|---:|---:|---:|
| 8/4 | 0 | 0 | 0 | 1 |
| 8/8 | 1 | 1 | 2 | 5 |
| Historical maxima | 1 | 1 | 5 | 6 |
| 13/13 | 1 | 1 | 5 | 6 |

At .60 only the coupled response with blade B reached 24. For 8/8 that happened on 80 of 480 starting phases under all perturbations. At .75 the historical option reached 24 on both rigid responses but signed plus A never exceeded two. No subsequent disturbance, tilt-induced lateral departure, spin, tool loading by impacts, acquisition, camera, feedback or preparation from a real release is modeled here. This is favorable one-dimensional feasibility. None of these counts is a measured success rate. A change in a prespecified test movement is not evidence of learning.

## What the records support

[Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) used a nominal 100°/s stroke setting. [Earlier 35°/s tests](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk58/README.md) used different output limits and poses and showed elbow saturation. The 35°/s check here is a simulated ceiling on movement sampled at 600 Hz, with no torque guarantee. The earlier ten recordings after the first request reached absolute increment maxima of 10/10/9 and increment changes 10/9/9 for shoulder/elbow/wrist. The later eight reached 7/8/8 on both measures. The initial jumps reach 14/17/28 across all recordings. We exclude them from the repeated-motion reference. The final target lacks a subsequent read and is also excluded.

Pooled three-axis RMS speed had 95th percentiles of 9.14°/s commanded and 9.76°/s measured across 18 activations. RMS jerk had 95th percentiles 14,635 and 11,013°/s³. The primary smoothness screen bounds measured jerk at 11,013 and jerk per speed at 1,655/s². Use rounded measurements over the full repetitive cycle at 30 Hz and actual unequal times on real traces. This compares sampled movement and cannot exclude vibration between reads.

* The historical offset candidate actually uses increments up to 10/9/9 and has command speed 20.37°/s RMS, jerk 18,279°/s³. Signed and coupled encoders have RMS speed 9.60 and 16.19°/s, jerk 9,904 and 9,157°/s³ and normalized jerk 1,032 and 565/s². Two omitted-recording responses peak at 37.9 and 46.3°/s. A low normalized jerk can conceal high sustained speed.
* Under the [additional exposure check](PHASE.md) also requiring both command and measured RMS speeds and command jerk within the observed 95th percentiles, only the smaller probes remain. The best requires .871. Useful practice should vary timing and mechanism while retaining early movement, jitter and post-stop travel comparisons. Learning how the moving face responds and sustaining a viable position deserve priority over larger commands.
* Hold each final target for 500 ms after stopping at every exchange phase. The table reports the largest summed absolute pitch travel on either rigid arm. Some stops exceed normal braking. With only compliant stops the 8/4 maximum drops to 35.6 counts. All historical offset stops fit their own limits. Their peak center travel is 26.2 mm, with a maximum 2.7 mm excursion outside the hold's endpoints across both arms. These tails extend beyond the available recordings.

## Verification

[Screen](full_screen.json) · [Sensitivity](full_stress.json) · [Vertical flights](flights.json) · [Code](../../scripts/continual/motion_margin86.py) · [Tests](../../tests/test_motion_margin86.py) · [Decision](decision.csv) · [Checksums](files.sha256)

Use the corrected files above. [First screen](screen.json) and [first sensitivity check](stress.json) used only the integer command block. On a nonintegral millisecond clock that can leave different actuator phases. The corrected horizon uses the least common multiple of the block and three reads. Largest consecutive-block speed mismatch on the finalists fell from .00661 to below .000003 m/s. Main receipt lag is 7.60 ms after sampled feedback. 18.37 ms includes status acquisition and is a separate timing stress. Ten omission fits use rigid only. A–D use the earlier two-mode blade models in place of any alternative bending.

With the [CL2079 environment](../cl2079_wrist_clock/README.md) and pinned public Git object, run from the repository root. Existing outputs are compared byte for byte. Append `--short` to the first two modules to reproduce the initial clock diagnostic.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 1 .venv/bin/python -m scripts.continual.motion_margin86_run
taskset -c 1 .venv/bin/python -m scripts.continual.motion_margin86_stress
taskset -c 1 .venv/bin/python -m scripts.continual.motion_margin86_flights
taskset -c 1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_motion_margin86.py
sha256sum -c artifacts/cl2086_motion_margin/files.sha256
```

12 tests passed including independent numerical impact roots and CL2083 position reissue. The initial screen and stress check and two corrected passes including vertical flights used 105.902 parent-process CPU seconds excluding compilers, inspection and tests.
