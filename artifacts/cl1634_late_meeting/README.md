# CL1634 · Five misses could reach the paddle, none earned a return

**Keep the original player.** On [CL1623's six matched openings](../cl1623_table_context/README.md), changing the later joint motion added two contacts and preserved all five legal siblings. Both new contacts were at the rim. Even choosing in hindsight among 72 movements per reply recovered zero nominal awards. A separate test of wrist angle, pan speed and earlier starts reached the same conclusion.

[Protocol](PROTOCOL.md) · [Public-input teacher](../../scripts/continual/late_meeting.py) · [Launch prefixes](../../scripts/continual/late_meeting_capture.py) · [Native test](../../scripts/continual/late_meeting_native.py) · [Scoring](../../scripts/continual/late_meeting_score.py) · [Trials](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_late_meeting.py) · [Hashes](files.sha256)

## A different meeting point after four identical writes

All 12 simulated launches reproduced the CL1623 public encoder histories and native events to the second cue. The CL908 decoder matched prior commands up to recovery or the end of its 46-command plan. Use the initial public ball forecast, reference, decoder and earlier optical body estimate. An offline nonlinear teacher explored both face orientations, nine landing targets, two lag estimates and two initial flight durations. Fit four starting points per combination using the approximate CL907 impact model with a meeting window up to 11 ticks early or late. Integrate the new approach, strike and braking rates through four-tick blends. Each alternative preserved the first four commands and measured joint history through the fifth read. Native feedback and independent tape replay checked all 2,628 conditions, including the unchanged movement. No simulator state or award entered the solver.

Select the lowest model cost. Apply it only if the original planned transverse gap exceeds CL919's 55 mm warning. This changed exactly the six misses. The five protected siblings and the existing contact fault stayed on their original movements. Those cue differences were known in advance on this selected roster. Even applying the first choice unconditionally preserved the five nominal wins.

| Movement | Nominal contacts | Legal nominal / −1 / +1 mm | Legal at all heights |
|---|---:|---:|---:|
| Original | 6 | 5 / 8 / 9 | 5 |
| Gated teacher | 8 | 5 / 7 / 7 | 5 |
| Ungated teacher | 7 | 5 / 6 / 6 | 5 |

Fixed actions across each height comparison. The gated teacher lost both shifted wins on 10669 and the +1 mm win on 11294. Removing the gate also lost contact on the 12062 sibling. No alternative repaired that contact fault at nominal height either. Zero stable rescues meant the conditional direct transfer test did not run. The teacher is too expensive for direct play. No deployment or online-learning claim follows.

## Changing wrist and drive independently

[Follow-up protocol](DRIVE.md) · [Interventions](../../scripts/continual/late_meeting_drive.py) · [Trials](drive.json.gz) · [Motion](../../scripts/continual/late_meeting_route.py) · [Results](routes.json) · [Full native reissue](../../scripts/continual/late_meeting_verify.py) · [Events](verification.json)

After seeing the first study, freeze its chosen ungated model target. Cross seven wrist roll changes, five terminal pan rates and three wrist pitch changes. Either retain the four original writes and blend as above or initiate directly from the second cue with the CL908 ramp. Test 105 combinations on each of 12 branches in both modes. Recheck all nominal wins and the unadjusted choices at ±1 mm. All 3,174 conditions passed independent tape replay. These are related interventions on the same arrivals.

| Opening | Initial gap, mm | Contacts among 36 ordinary / 36 reversed face fits on the miss | Contacts among 105 late / immediate on the miss | Sibling legal among 105 late / immediate |
|---|---:|---:|---:|---:|
| 13551 | 60 | 4 / 3 | 42 / 42 | 26 / 27 |
| 12062 | 104 | 0 / 0 | 0 / 0 | 0 / 0 |
| 11294 | 119 | 20 / 24 | 105 / 105 | 30 / 32 |
| 10669 | 71 | 29 / 29 | 105 / 105 | 34 / 34 |
| 10318 | 130 | 0 / 6 | 0 / 0 | 44 / 45 |
| 11882 | 131 | 14 / 0 | 35 / 35 | 22 / 19 |

The face columns describe the orientation requested in the fit. The arm can fall short. The first screen touched 129 of 432 alternatives on the six misses, the second 287 of 630 at each onset. Every nominal contact decision in the second screen matched between onsets. Zero legal returns on those six arrivals. Nine of the 525 nominal paired choices on the five legal siblings changed award when initiated immediately. The unadjusted choice retained them all at both onsets.

## Where the two new contacts went

From launch, reissue the selected late commands on 11294 and 10669 through the end of the point. The opponent had already returned legally. Both balls fell to the floor on the arm's side without another opponent stroke. Departure velocities matched the isolated tests.

| Opening | Intended / actual contact tick from cue | Contact radius, mm | Exit x, forward, vertical in m/s | Outcome |
|---|---:|---:|---:|---|
| 11294 | 32.42 / 34.75 | 75.94 | −.85, −1.66, +1.31 | Continued backward |
| 10669 | 32.12 / 34.62 | 75.55 | −1.57, +1.65, +2.28 | Wide left, short of net |

The blade radius is 76 mm. At the rounded target tick, the measured pan angles were .496 and .503 rad short. Initiating at the cue reduced each error by less than .003 rad. Reaching the targets from the cue in 32 ticks required average pan speeds of 3.45 and 3.46 rad/s. Peak measured speeds before those ticks were 2.84 and 2.85 rad/s. These observed peaks are specific to these movements. The fitted optical body put the measured normals 23.5° and 25.7° away from the planned normals at that read. Test whether an earlier moving preparation or a target chosen for achievable travel helps before refining terminal drive. Earlier than the cue was outside this study.

## Motion and limits

On each of the six original misses compare the unadjusted movements through the shortest common measured prefix, including the preceding read. Sum variation and turns over all five axes then average over branches. Count a sign change when both adjacent magnitudes exceed .001. Derive joint velocity from encoder increments at 60 Hz and jerk from second differences of velocity.

| Movement | Command variation / turns | Velocity variation, rad/s / encoder turns | RMS speed, rad/s | RMS jerk / RMS speed, s⁻² |
|---|---:|---:|---:|---:|
| Original | 3.60 / 1.17 | 23.33 / 3.00 | 1.577 | 431 |
| Late | 4.87 / .50 | 22.95 / 3.83 | 1.775 | 465 |
| Immediate | 4.65 / .33 | 21.89 / 3.17 | 1.776 | 439 |

The two alternatives ran at similar speed. Original speed differed. The teacher increased measured turns despite fewer command reversals. Individual grades stop at the targeted return. These development interventions cannot establish rally performance, retention beyond the matched controls, hardware behavior or qualification.

## Reproduction and cost

From the repository root use the existing environment and one available core. Check the committed data directly. Regenerate only in a disposable checkout with generated outputs absent. Timings and hashes can vary. The follow-up locks the provided first report, so retain the committed results.json when replaying that stage.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1634_late_meeting/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_late_meeting.py
```

```sh
taskset -c 3 .venv/bin/python -m scripts.continual.late_meeting_capture
taskset -c 3 .venv/bin/python -m scripts.continual.late_meeting_native
taskset -c 3 .venv/bin/python -m scripts.continual.late_meeting_score
taskset -c 3 .venv/bin/python -m scripts.continual.late_meeting_drive
taskset -c 3 .venv/bin/python -m scripts.continual.late_meeting_verify
taskset -c 3 .venv/bin/python -m scripts.continual.late_meeting_route
```

Shell user plus system CPU including child processes was 49.80 s for capture, 110.87 for the main test, 124.47 for the follow-up and 17.46 for full reissue. Scoring took 2.14 and two pytest runs took 4.11 combined, for 308.85 CPU seconds. Read-only inspection used roughly another 15 s. No new starts or reserved trials.
