# CL1854 · What one ordinary movement taught the next

**The learner tracked a changed task better after one movement on the same simulated arm.** On 24 new pairs, second-movement error fell from 2.266 counts with reset to 2.159 with memory. Memory also helped after restoration, but hurt on the first change of arm. The new controller matched average speed and reduced rapid turns. The arm moved farther after a stop request. Keep this as a tracking experiment and preserve the existing players.

![Tracking and stopping errors on 192 movements, with an intervention at the final braking read](stopping.png)

## The independent check

These 192 exercises test the speed-limited motor selected from the earlier comparison below. Each history interleaves eight requests from held-out table segments and new random goals. The first two movements use the same body and different tasks. Two axes change speed class at an unannounced remount, and all three get new parameters. The original body later returns. No actor sees these events or any upcoming requests. The comparison is on three pitch axes at 30 Hz. It does not score hits or establish transfer to a physical arm.

The target is the position of a nominal practice arm following the raw requests. Errors are mean absolute integer-encoder discrepancies against that filtered target, averaged across all three axes and 31 reads. Raw applies only the shared command bounds. Reset forgets earlier movements. Frozen keeps the prepared estimate for the active readout and still learns for later movements. Latest omits the older history. No prep ignores the current preparation. Repeats include the second movement.

| Window | n | Raw | CL1851 | Limited | Reset | Frozen | Latest | No prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First use | 24 | 2.546 | 2.393 | 2.332 | 2.332 | 2.391 | 2.332 | 2.498 |
| Second task | 24 | 2.460 | 2.397 | 2.159 | 2.266 | 2.168 | 2.159 | 2.090 |
| First change | 24 | 2.160 | 2.199 | 2.190 | 2.157 | 2.255 | 2.203 | 2.330 |
| First restoration | 24 | 2.364 | 2.313 | 2.315 | 2.400 | 2.272 | 2.420 | 2.314 |
| Repeats | 84 | 2.249 | 2.235 | 2.145 | 2.246 | 2.174 | 2.162 | 2.110 |
| All | 192 | 2.247 | 2.229 | 2.169 | 2.236 | 2.199 | 2.205 | 2.213 |
| First five reads | 192 | 1.845 | 1.777 | 1.675 | 1.692 | 1.684 | 1.692 | 1.805 |

On the second task, memory changed the first issued step on 11/24 and active commands on 21/24 compared with reset. Early two-read forecast error fell from .831 to .567 counts and first-five tracking error from 1.998 to 1.895. At the arm change the forecast comparison reversed from .862 to .934. Forecasts assume no additional command after the present write and score actual displacement, including the effect of any intervening write. Each actor receives its own feedback.

Weighting movements equally and omitting one entire history at a time, minimum tracking benefits were .084 on the second task vs reset, .091 and .018 on repeats vs reset and frozen, and .079 on restoration vs latest. No prep did better on repeats. Frozen was better on restoration. The full motor beat raw in 16/24 histories, losing eight, and on 112/192 movements, losing 79 and tying one. At the prespecified two-count threshold it gained 23 and displaced eight vs raw (81 → 96), gained 11 and displaced two vs reset (87 → 96). Threshold crossings measure tracking only.

**Where the advantage stops.** Relative to raw, table segments improved 2.067 → 1.826 but random goals worsened 2.427 → 2.512. Comparing memory against reset instead, both improved (1.879 → 1.826 and 2.594 → 2.512). With weak preparations (≤2 counts, n=37), raw scored 2.300 vs 2.413 limited. On the 90 references requiring a rate adjustment at the stop, raw scored 2.355 vs 2.187 limited. The other 102 tied at 2.152 to three decimals. The mixed schedules alone cannot establish broad transfer.

## How prediction changes the command

Use [CL1849](../cl1849_response_library/README.md)'s impulse library from table practice on 256 artificial arms. Condition on current preparation using [CL1850](../cl1850_ready_posterior/README.md), then update each read from issued commands and integer encoder changes. A preparation replays one of 24 ordinary simulated Ready command histories on the current body. The separate active exercise starts at rest. This is automatic calibration from simulated movement, without any additional test pulses. The active requests and body model are independent of ball outcomes.

The sum of each expected impulse estimates travel per count. Its normalized first moment estimates delay. Refine travel using previous endpoint readings after eight unchanged writes, weighting each stored observation by how well its response hypotheses fit this preparation. Aim at a scaled accumulated position with a bounded timing correction. Blend the desired increment with the requested and last issued increments. A stationary request permits one decelerating step per joint, then zero. The speed limit compares cumulative squared steps plus one mandatory brake read with a parallel bounded raw stream at every prefix. It caps commands only. No future reference, simulator law, teacher, gradient or action search enters the motor.

Earlier endpoints helped within this design (2.190 without them). But removing the entire travel adjustment and using only timing scored 2.146, better than 2.169. Removing timing scored 2.229. Generic practice scored 2.171, narrow table 2.208, fixed broad mean 2.368 and cyclically misassigning the joint estimates 2.619. These controls leave little basis for crediting table-specific training or the gain correction alone.

## Speed and stopping

Every actor obeyed 34 counts of relative travel, eight per read and four change of step. All limited prefixes met the squared-speed bound. Independent plant replay reproduced the integer receipts. The learner uses only these receipts. Continuous simulated motion below is for grading. RMS speed in degrees/s, RMS jerk divided by RMS speed in s⁻², rapid turns in shoulder/elbow/wrist order. A rapid turn follows another reversal within three clock reads, ignoring speeds ≤3°/s without shortening intervals.

| Signal | Speed | Jerk / speed | Rapid turns | First motion, read | Travel after request | Overshoot | Settling, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw commands | 10.869 | 754 | 5/1/4 | 1.109 | 1.443 | 0 | 15.6 |
| CL1851 commands | 10.674 | 815 | 6/6/15 | 1.104 | 3.516 | .693 | 88.9 |
| Limited commands | 10.714 | 683 | 2/1/3 | 1.130 | 2.219 | 0 | 27.3 |
| Raw motion | 9.216 | 391 | 0/0/1 | 2.510 | 14.041 | 1.082 | 213.0 |
| CL1851 motion | 9.021 | 368 | 0/0/0 | 2.745 | 13.692 | .818 | 216.3 |
| Limited motion | 9.114 | 358 | 0/0/0 | 2.885 | 15.148 | 1.188 | 224.3 |

All variants use the same 16 active and 15 hold reads. First motion is the first axis above 3°/s. Active measured velocity errors were 3.028, 2.673 and 2.893°/s in the same order. Travel is the largest cumulative absolute joint displacement during the 500 ms hold. Overshoot is the largest excursion outside a joint's start-to-end range, both in counts, then averaged over movements. Worst limited travel was 38.902 vs 38.608 raw. Settling is the first time all three axes stay within .5 count of their **observed** endpoint. This finite window cannot establish stillness. CL1851 continued beyond the first brake on 165/192 movements vs zero for limited and raw.

| Distance to final nominal position, continuous counts | 0 ms | 100 ms | 200 ms | 300 ms | 400 ms | 500 ms |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 6.744 | 2.276 | 1.457 | 1.415 | 1.400 | 1.396 |
| CL1851 | 7.115 | 2.396 | 1.535 | 1.481 | 1.459 | 1.457 |
| Limited | 7.735 | 2.417 | 1.472 | 1.378 | 1.345 | 1.349 |
| Mandatory braking on every zero request | 7.707 | 2.739 | 1.886 | 1.809 | 1.788 | 1.791 |
| Replay changing only the final brake | 7.735 | 2.737 | 1.841 | 1.757 | 1.727 | 1.731 |

**One consequential read.** Preserve all earlier commands and observations. Replace only the limited actor's 17th step with the smallest permissible braking step. This evaluator-only replay changed 116 movements. Whole error rose 2.169 → 2.332, hold error 1.776 → 2.113 and travel fell 15.148 → 14.922. It displaced 16 threshold successes and saved none. The slower recovery relative to raw was already apparent when the active requests ended. A useful next test would estimate pending motion from issued commands before the request stops, then protect both travel and timing when the next request is unknown.

## How the comparison was chosen

Each stage had its own protocol and source pins before running. Reused means the original 24 × 6 [CL1851](../cl1851_body_tracking/README.md) histories with both earlier actors' exact commands, positions and receipts verified. Mixed, speed and brake use separate 24 × 8 histories in the same discrete simulation family. Fresh histories are development evidence. There are no active cameras, new ball trials, sealed starts or deployment changes.

| Stage | Comparison | First five | All | Measured speed | Measured rapid | Mean travel |
|---|---|---:|---:|---:|---:|---:|
| Reused | Raw → calibrated | 1.746 → 1.491 | 2.365 → 2.161 | 8.81 → 9.57 | 2 → 1 | 11.74 → 13.71 |
| Mixed | Raw → calibrated | 1.720 → 1.476 | 2.290 → 2.062 | 8.99 → 9.79 | 1 → 5 | 14.13 → 16.42 |
| Speed | Raw → immediate brake and budget | 1.744 → 1.525 | 2.270 → 2.365 | 9.29 → 9.08 | 2 → 0 | 13.70 → 14.57 |
| Speed | Budget only | 1.508 | 2.182 | 9.15 | 1 | 14.72 |
| Brake | Raw → budget only | 1.845 → 1.675 | 2.247 → 2.169 | 9.22 → 9.11 | 1 → 0 | 14.04 → 15.15 |

In each summary, `full` names that stage's primary actor. It means calibrated in the first two panels, immediate braking plus the budget in Speed, and the budget with one braking read in Brake. The `terminal_replay` column is a diagnostic on Brake, excluded from the actors' learning histories.

The first two panels exceeded the 5% speed tolerance. Reused first-switch error rose 2.570 → 2.572. Memory lost to reset at the first change on both (2.572 vs 2.519, 2.186 vs 2.103). On mixed, the second task improved vs reset 2.188 → 2.082 and restoration vs latest 1.918 → 1.806. The speed experiment then failed on overall error despite better early tracking. Its unbudgeted comparison scored 1.994 at 9.93°/s. Immediate braking alone scored 2.219 at 9.83°/s. The budget-only ablation warranted the independent brake check above. **Reject promotion** because first-change tracking and post-request travel still fail, even with comparable speed.

## Reproduction

| Stage | Protocol and sources | Trajectories | Statistics |
|---|---|---|---|
| Reused and mixed | [Protocol](PROTOCOL.md) · [pins](sources.json) | [results](results.json.gz) | [summary](summary.json) · [fixed times](stops.json) |
| Speed | [Protocol](SPEED.md) · [pins](speed_sources.json) | [results](speed.json.gz) | [summary](speed_summary.json) · [fixed times](stops.json) |
| Brake | [Protocol](BRAKE.md) · [pins](brake_sources.json) | [results](brake.json.gz) | [summary](brake_summary.json) · [fixed times](brake_stops.json) |

[Controller](../../scripts/continual/body_practice.py) · [Limiter](../../scripts/continual/body_practice_speed.py) · [Scoring](../../scripts/continual/body_practice_score.py) · [Tests](../../tests/test_body_practice.py) · [Checksums](files.sha256)

Ten targeted tests passed. The three recording runs used 87.45, 75.12 and 64.77 CPU seconds. With scoring, chart generation and the final targeted test run, the total was 238.57 CPU seconds, excluding development checks.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md). From the repository root check the delivered files with `sha256sum -c artifacts/cl1854_body_practice/files.sha256`. For regeneration use a separate copy with only the generated trajectories, summary JSON files, stops JSON files and chart absent. Retain the three source JSON files and protocols. Writers refuse replacement. Rerun in this order because later locks include the earlier summary.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
root=artifacts/cl1854_body_practice
.venv/bin/python -m scripts.continual.body_practice_trials
.venv/bin/python -m scripts.continual.body_practice_score
.venv/bin/python -m scripts.continual.body_practice_followup
.venv/bin/python -m scripts.continual.body_practice_score --source "$root/speed.json.gz" --output "$root/speed_summary.json"
.venv/bin/python -m scripts.continual.body_practice_stop
.venv/bin/python -m scripts.continual.body_practice_check
.venv/bin/python -m scripts.continual.body_practice_score --source "$root/brake.json.gz" --output "$root/brake_summary.json"
.venv/bin/python -m scripts.continual.body_practice_plot
.venv/bin/python -m pytest -q tests/test_body_practice.py
```
