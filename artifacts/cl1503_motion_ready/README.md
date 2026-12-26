# CL1503 · The arm stopped but the simulated blade kept moving

[Protocol](PROTOCOL.md) · [Feedback](../../scripts/continual/motion_ready.py) · [Actuator bridge](../../scripts/continual/motion_ready.cjs) · [Replay and scoring](../../scripts/continual/motion_ready_score.py) · [Tests](../../tests/test_motion_ready.py) · [Results](results.json.gz)

**Reject the return change.** Across 36 simulated returns, all five encoder readings stayed constant throughout the final half second on every updated return. The blade still moved more than 1 mm within 100 ms on six of them. Three first exceeded the limit after the initial 100 ms. Motion on one return more than doubled. The startup estimate alone gave lower average travel and fewer reversals than the estimate updated from play.

## What changed

On each [CL1175](../cl1175_soft_mount/README.md) wide preparation, fork from exactly the same preceding actuator history, moving attachment and ten idle reads. Keep the existing public target, 30 Hz clock, one-second return budget, three-degree absolute bound and two-count step limit. Each branch ends after another half second at the target. These are empty movements before the next offer. No release decision, ball test, live change or hardware validation.

The new readout uses quantized encoders and earlier commands to follow a damped oscillation. The prior 90 readings initialize it. A local eight-tap response from the archived startup movement accounts for commands still taking effect. For each pitch axis, compute the sensitivity of the remaining vibration to advancing a count now and distributing the opposite change evenly over the rest of the return. Apply a bounded shift from that sensitivity to the current ramp position. The readout uses a geometric sum, without candidate search or simulation. Every axis moves monotonically to its destination.

The matched ramp adds two ticks of room to the fastest common ramp on nonempty moves. The three feedback arms finished on exactly the same tick as that matched ramp in every case. Frozen uses the [startup camera fit](../cl1049_empty_response/README.md). Updated uses [earlier public observations of play](../cl1055_play_settling/README.md) when available. Exchange takes the corresponding optical model from the next installation in cyclic order. All three retain the local joint response. Rebuild earlier learning from the original player's history for each fork. A change here cannot affect the preceding lessons. The study tests a return decision after assisted startup and past simulated play.

## Blade travel at a common deadline

At the one-second mark, score 13 overlapping windows of 100 ms through the following half second using dense three-dimensional blade centers. The first two numeric columns summarize each preparation's worst window. A flag means path over 1 mm or speed over 50 mm/s. All flags were for path. The last column gives median blade travel from the end of the final changed command interval through the end of the fork.

| Return | Mean mm | Worst mm | Flags / 36 | First flagged late | Peak mm/s | Since last change, mm |
|---|---:|---:|---:|---:|---:|---:|
| Original coordinated | .610 | 1.441 | 7 | 5 | 15.70 | 9.88 |
| Fastest ramp | .630 | 1.696 | 6 | 0 | 21.57 | 13.12 |
| Matched ramp | .652 | 1.713 | 7 | 4 | 19.78 | 11.68 |
| Frozen | .551 | 1.427 | 6 | 4 | 16.39 | 10.75 |
| Updated | .569 | 1.911 | 6 | 3 | 21.21 | 10.14 |
| Exchange | .619 | 1.591 | 6 | 4 | 18.63 | 11.05 |

Updated reduced travel on 22, raised it on 13 and tied once versus original. It cleared 117501 and 117507 and added 117504. The mean reduction was 6.7% versus original and 12.7% versus matched ramp, both below the 15% screen. Versus frozen, updates changed 28 command sequences, improving 16 and worsening 12. The same six returns were flagged. Leaving out the installation most favorable to updating put it .049 mm behind frozen and .007 mm behind exchange.

On the first four preparations frozen and updated were identical, averaging .719 mm versus .947 original, .926 matched and .853 exchanged. One flag versus two original. On the remaining 32 they averaged .529 frozen and .550 updated versus .568 original. The four installations were previously examined, including grip changes and restoration. First preparations followed a supplied exercise.

### The new failure on 117504

The first grip change on setup one required 30, 30 and 29 pitch counts in the same direction. Original reached the target in 19 writes. Updated, frozen and matched reached it in 17. Worst path rose from .852 mm original to 1.911 updated, 1.427 frozen and 1.713 matched. Even the fastest ramp exceeded the limit. All three optical models used 10 rad/s. The estimated decay changed from 2.5 to 1 per second after play, with coupling falling from .475 to .300. This example does not isolate either parameter.

A post hoc check used the simulated mount state only for grading. For each damped mode compute the free oscillation envelope at one second from displacement x and speed v as hypot(x, (v + decay × x) / frequency), including the mode's coupling. On 117504 the slower mode retained 2.21 mm of amplitude updated, 1.66 frozen and 1.14 original. The faster mode retained .34, .35 and .47 mm respectively. The rigid center moved under .000001 mm during every updated 100 ms window. No rigid comparison flagged. The measured loss here came from oscillation of the simulated attachment. The mechanism of the user's observed motion remains unknown.

## Whole-arm motion

Use all five axes over the same 1.5 seconds. Speeds are active RMS degrees/s and jerk divided by speed is in inverse seconds squared. Medians use the 32 issued and 30 measured preparations active above 3°/s for every controller. Sum turns over all 36 preparations. Only shoulder and elbow reversed appreciably. No issued references reversed. Coordination is the median share of active time with two or more moving axes.

| Return | Issued speed / jerk per speed | Measured speed / jerk per speed | Shoulder / elbow turns | Coordination |
|---|---:|---:|---:|---:|
| Original | 8.13 / 653 | 6.20 / 659 | 43 / 5 | 62% |
| Fastest ramp | 8.22 / 777 | 6.89 / 654 | 43 / 3 | 70% |
| Matched ramp | 7.43 / 891 | 6.33 / 682 | 37 / 2 | 64% |
| Frozen | 7.66 / 877 | 6.31 / 688 | 35 / 3 | 59% |
| Updated | 7.67 / 853 | 6.41 / 706 | 40 / 1 | 62% |
| Exchange | 7.67 / 851 | 6.30 / 700 | 41 / 4 | 59% |

Fewer turns did not carry over to smoother measured acceleration changes. During the last half second, maximum joint overshoot beyond the interval between first and final readings was .0082° at the shoulder on original and zero on all alternatives. A useful next test would measure how much the slow vibration can actually be reduced during large same-direction moves near the joint rate ceiling. Require evidence from a moving blade alongside the joint readings before interpreting a quiet hold.

## Verification

The unchanged trajectory matched every archived measured reading and all 468 original motion windows. Repeating the complete experiment reproduced all 216 command histories and motion scores exactly. The repeat added the separately labeled diagnostic of encoder changes and mount state. No setting changed. The compressed archive contains every branch, per-axis scores, targets in counts, learned optical estimates, source hashes and the final grade. It uses [CL753](../cl753_repeat_settling/README.md) repeated disturbances of both signs as assigned in CL1175. This test cannot establish transfer to unseen mechanics, zero disturbance, the real attachment, another skill or continuous play.

From the repository root with the historical public Desk object available, run the first two checks without simulator setup. The full replay also needs the existing simulation environment and Node.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_motion_ready.py
.venv/bin/python -m scripts.continual.motion_ready_score
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.motion_ready_score --replay
```

Use `--record` in place of `--replay` to regenerate in a checkout without the result file. Single-threaded numerical work. Pilot 82.77 CPU seconds, full repeat with scoring 74.86, group-one baseline check 7.26, equality check .34 and cached verification .40, totaling 165.63 including child processes and excluding environment inspections, development checks and tests. Seven tests passed.
