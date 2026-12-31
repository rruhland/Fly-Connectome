# CL1974 · Earlier braking and a measured restart rescued five high replies

**Try the locked player in an integrated game.** On all 115 historical CL1102 follow-ups it returned 96 legally, up from 91. Four new awards were on previously untouched arrivals. It rescued five nominal losses with zero displaced wins. Stable replies increased from 82 to 84. Five previously unstable outcomes became stable and three became unstable. The six-command-sequence comparison on every shot used the same incoming flight and optical history. It does not measure the later opponent response, complete games, or adaptation under changed play.

[Protocol](PROTOCOL.md) · [First development decision](CHALLENGE.md) · [Independent lock](CONFIRM.md) · [All counts, motion and audit](results.json) · [Checksums](files.sha256)

## Movement

The CL1969 high drive often reached the ball with the shoulder still braking after a large reversal. Its 19 front drives in CL909 all scored, only nine stably. An initial ±1 mm height change on the CL1951 high paths produced a median arrival spread at the forecast plane of 54 mm on CL909 and 52 mm on CL914. Paired native trials test all three incoming heights with the identical commands. A stable award requires all three. The optical history is still the nominal one.

Use the same CL1969 public body and optical acquisition. A CL1962 extra 640 × 480 overhead lens looks down on the opponent with two reads of delay. At recovery +8, use imagery through recovery +6 and the existing assisted ball track. Predicted arrival height above 1.16 m starts the common preparation. The public receipt and early inward packets can then lead to an ordinary withdrawal, a rear approach or the high forehand. CL909 early forecasts exclude the current game. The other panels use all prior CL909 optical and motor practice. No backpropagation or native predictions enter deployment.

On the forehand, the [new controller](../../scripts/continual/rally_extension.py) uses separate durations for the change from approach velocity to drive velocity. The shoulder needs more time than the pan. In CL1969 practice, under a large reversal with measured speed from −.02 to −.01 rad/read along the drive axis, median available deceleration was about .0093 rad/read² in pan, .0032 in shoulder and .0039 in elbow. Give the five axes 7.5, 13, 11.5, 7 and 5 reads respectively when time permits. Apply more of the velocity change early and keep a short interval at full drive. Bound every joint increment and retain smooth entry and release.

The smooth player adjusts the remaining path from the new optical estimate after the bounce. A second player, called reset here, recomputes the remaining increments at that same observation from the current five measured angles and their one-read differences. This resets a planned motion without changing the actual arm or its history. The servo control instead adds angle and rate feedback on every read. A fourth comparison lengthens all braking intervals by 27%. Repeat from both the smaller and wider early postures of CL1969. Other strokes retain their CL1969 actions. The [live adapter](../../scripts/continual/rally_extension_live.py) accepts the current public readings and ordinary rate only. No projected native path, search, hidden side or future packet.

## Development and selection

| Player | CL909 legal / stable of 159 | CL909 high of 58 | CL914 legal / stable of 113 | CL914 high of 44 |
|---|---:|---:|---:|---:|
| Ordinary | 135 / 123 | 52 | 89 / 84 | 36 |
| CL1969 joint | 141 / 127 | 58 | 89 / 82 | 36 |
| Joint smooth | 141 / 133 | 58 | 94 / 88 | 41 |
| Joint servo | 141 / 133 | 58 | 95 / 88 | 42 |
| Joint reset | 141 / 133 | 58 | 95 / 89 | 42 |
| Joint longer | 140 / 131 | 57 | 94 / 87 | 41 |
| CL1969 wide | 141 / 127 | 58 | 92 / 84 | 39 |
| Wide smooth | 141 / 129 | 58 | 95 / 87 | 42 |
| Wide servo | 141 / 129 | 58 | 95 / 88 | 42 |
| Wide reset | 141 / 130 | 58 | 95 / 86 | 42 |
| Wide longer | 141 / 130 | 58 | 95 / 88 | 42 |

The [CL909 pilot](brake.json.gz) retained all 19 forehands with smooth and reset, each stable in 15 cases from the smaller posture. Median radius fell from 52 to 34 and 35 mm respectively. Smooth was primary in the [CL914 development check](challenge.json.gz). It gained six and lost one, with 11 of 15 front drives stable. Reset gained six with no displacement, five on previously untouched balls, and retained 12 of 15 stably. Three gains were on each lateral side beyond .15 m. First six games rose from 9/15 to 11/15, first follow-ups from 20/24 to 21/24. CL914 informed selection of joint reset for confirmation. No fitting used CL914.

## Independent historical check

[CL1102 original](../cl1102_inward_play/original/live-0.json.gz) has 24 games disjoint from the development games. The [capture](../../scripts/continual/rally_extension_capture.py) replayed its archived commands, recorded the early public view and recovered 230 native arm states. The [check](confirm.json.gz) reissued the ordinary and modified commands on all 115 follow-ups. The new motion remained frozen, preserving ordinary historical optical revisions on the original path.

| Player | Legal | Stable | High of 40 | Gains / displacements | First six games of 15 | First follow-up of 24 |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 91 | 82 | 31 | — | 9 | 20 |
| Joint reset | 96 | 84 | 36 | 5 / 0 | 10 | 21 |
| Joint smooth | 96 | 83 | 36 | 5 / 0 | 10 | 21 |
| CL1969 joint | 92 | 80 | 32 | 1 / 0 | 9 | 20 |
| Wide reset | 95 | 80 | 35 | 5 / 1 | 10 | 21 |
| Ball only for early forecast | 92 | 83 | 32 | 1 / 0 | 10 | 21 |

On the 11 selected forehands, the ordinary player touched six and won five. Joint reset touched all 11 and won ten. Six were stable, up from two. Across all 115, three of the five nominal rescues were stable. At −1 mm the total fell from 95 to 94 and at +1 mm rose from 93 to 97. All five nominal gains were left of −.15 m. Central replies remained 24 of 25 and right-side replies 37 of 49. Of four remaining high losses three received an early estimate below the activation threshold. The other touched without scoring. These results support the braking change and leave limited evidence for the separate benefit of resetting the motion over the smooth correction.

No guard failures. On matched five-axis windows from recovery +4 to at most 46 reads after the cue, measured RMS speed rose from 1.152 to 1.155 rad/s, rapid turns fell 3.64 to 3.21 per second and jerk per speed rose 901 to 928 s⁻². Issued normalized speed fell .222 to .219, rapid turns rose zero to .020 per second and jerk per speed rose 1,020 to 1,071. A rapid turn repeats a reversal within three reads with both increments above .001. The score file includes per-axis values and displacements.

## Reproduction and scope

The [scorer](../../scripts/continual/rally_extension_score.py) reissued all 340 changed or matched development drives across the two postures and all 690 confirmation command sequences. 768, 582 and 945 native height checks on CL909, CL914 and CL1102 respectively, sharing identical ordinary branches. Unaffected development outcomes remain the verified CL1969 controls. Native response callbacks are checked against the ordinary command engine. About 364 CPU seconds for the retained runs and tests, plus brief inspections and initial audit repairs. In the diagnostic servo comparison the first command also needs the last measured preparation angle. The selected reset path reads consecutive angles after the cue. No launcher, hardware, roster, referee or opponent changes.

Use table-tennis 777098c8f6d93bbb4b7ed20e516b4257f662f0c7 and the pinned CL1960, CL1962, CL1964 and CL1969 products. Regenerate only in a separate copy. The two decision documents pin the original timed reports. Retain the original reports when checking later stages, or compare results without timing and refresh the hashes in a scratch copy before proceeding. Four focused tests and the four CL1969 tests pass.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1974_rally_extension/files.sha256
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_extension.py tests/test_rally_canopy.py

# Regeneration only
taskset -c 2 .venv/bin/python -m scripts.continual.rally_extension_court 909
taskset -c 2 .venv/bin/python -m scripts.continual.rally_extension_pilot
taskset -c 2 .venv/bin/python -m scripts.continual.rally_extension_court 914
for part in challenge capture confirm score
do
  taskset -c 2 .venv/bin/python -m "scripts.continual.rally_extension_$part"
done
```
