# CL1969 · A high drive reached six more balls and traded two wins for two losses

**Retain ordinary play.** The locked primary player made 89 legal replies on 113 CL914 follow-ups. It gained two previously untouched returns and displaced two wins. Neither gain survived both 1 mm height changes. Stable awards decreased from 84 to 82. A wider preparation gave 92 nominal and 84 stable. Unconditional preparation with no camera forecast gave 94 nominal and 84 stable. These secondary comparisons do not meet the [predeclared transfer decision](TRANSFER.md). The overhead camera has yet to show its value for this high drive.

[Protocol](PROTOCOL.md) · [Calibration plan](CALIBRATION.md) · [Audit and all scores](results.json) · [Checksums](files.sha256)

## Development

The CL1964 forehand faced downward too often. This [optical teacher](../../scripts/continual/rally_canopy_teacher.py) meets the ball closer to the shoulder's lateral plane, turns the pan and wrist in the same direction and penalizes changes in face angle, speed and net clearance around the intended contact. A numerical fit using public optical practice, an approximate flight response and the optically fitted body produced [4,004 demonstrations](bank.npz) from CL909 cues above 1.14 m and perturbations, including mirrored examples. No backpropagation.

At recovery +8 the [first player](../../scripts/continual/rally_canopy.py) uses a CL1962 extra 640 × 480 overhead camera on the opponent and the historical assisted ball track. The two-read image delay admits views only through recovery +6. An estimated height above 1.16 m starts a common shoulder rise and preliminary movement toward that side. The first inward packet after public receipt starts the next optical estimate. Three reads later the player may commit to a drive. Update at the ordinary cue and from a post-bounce observation. Issue five continuous rates based on joint references. Whole-game exclusion applies to the two early predictors. The motor demonstrations and calibration include all CL909 practice.

In [the first practice](practice.json.gz), 159 follow-ups gave 135 ordinary legal replies and 123 stable. Both preparations rescued all six high failures. The smaller preparation displaced 22 wins and gave 119 legal, 96 stable. The larger displaced 18 and gave 123 legal, 97 stable. Without the last optical revision the smaller movement gave 117 legal, 101 stable. Across 45 attempts by the smaller drive, 42 touched and 27 returned legally. The [calibrated player](../../scripts/continual/rally_canopy_calibrate.py) estimates median errors from both sets of reached angles and rates at the intended meeting time. Shoulder lag .067 rad and speed shortfall .0107 rad/read. Advance braking by up to two reads. Compensate 84% of measured position error and 58% of speed error. Use the packet four to six reads after inward sight, with learned correction to the public arrival estimate. Choose between front and CL1960 rear drives using the practiced contact radii. See [the lock](TRANSFER.md) for numerical criteria. Joint denotes the smaller preparation, wide the larger. Raw omits the extra braking and lag adjustment, rear uses only the rear bank. Ball omits the extra lens from the first predictor. Always prepares on every opportunity with no side hint.

| Player | CL909 legal / stable of 159 | High / 58 | CL914 legal / stable of 113 | High / 44 | CL914 gained / displaced | CL914 touches | First six / 15 | First follow-up / 24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 135 / 123 | 52 | 89 / 84 | 36 | — | 100 | 9 | 20 |
| Joint | 141 / 127 | 58 | 89 / 82 | 36 | 2 / 2 | 106 | 9 | 20 |
| Wide | 141 / 127 | 58 | 92 / 84 | 39 | 3 / 0 | 106 | 9 | 21 |
| Raw | 141 / 123 | 58 | 88 / 81 | 35 | 2 / 3 | 104 | 9 | 20 |
| Rear | 138 / 124 | 55 | 90 / 84 | 37 | 1 / 0 | 102 | 9 | 20 |
| Ball | — | — | 89 / 84 | 36 | 0 / 0 | 100 | 9 | 20 |
| Always | — | — | 94 / 84 | 39 | 5 / 0 | 105 | 10 | 22 |

The [calibrated practice](calibrated.json.gz) primary movement prepared 66 times. All 19 front drives scored across lateral magnitudes .072–.380 m. Only nine remained legal at all three heights. The rear drive gave 24 of 24 and 21 stable. All 23 withdrawals retained ordinary awards. Central replies within .15 m rose 33 to 36 of 37. First six games improved 38 to 39 of 44 and first follow-ups 22 to 24 of 24.

During [transfer](transfer.json.gz), 44 preparations led to 15 front drives at lateral magnitudes .115–.313 m, 16 rear drives and 13 withdrawals. All 15 front drives touched compared with nine ordinary touches. Both players received eight nominal awards on those 15. Three new touches at the positive lateral side caught the blade 74–76 mm from center and departed backward. The rear drive retained 16 of 16 and withdrawals 12 of 13. Across all central returns the new movement went from 37 to 36 of 39. CL914 informed the question through earlier studies. The transfer comparison remains a development challenge.

## Evidence and limits

Native recovery cuts keep each incoming ball and public optical history fixed and reissue the moving arm through the cue. A stable award requires nominal and both ±1 mm incoming height checks with identical commands. Changed practice branches use new native runs and unchanged rows outside the experiment retain the archived CL1935 checks. Transfer runs every ordinary movement again. 696, 708 and 1,068 native checks respectively. All ordinary histories, contacts and awards matched. No guard failures. The [scorer](../../scripts/continual/rally_canopy_score.py) verified all 2,222 nominal command sequences from public evidence, masking images beyond the latency limit. A [live controller](../../scripts/continual/rally_canopy_live.py) with [prior weights](player.npz) issued the 110 primary practice and transfer preparations one command at a time with exact agreement. Median time to reissue a complete changed transfer reply was 4.7 ms, excluding sensing and early lens fitting.

Across common windows from recovery +4 through at most cue +46 on all 113 transfer cases, measured five-axis RMS speed rose 1.149 to 1.157 rad/s, rapid turns fell 3.55 to 3.33/s and jerk per speed rose 902 to 921 s⁻². Issued normalized speed .221 to .219, rapid turns zero to .005/s and jerk per speed 1,043 to 1,060. A rapid turn repeats a reversal within three reads with both increments above .001. The audit includes per-axis speed, jerk, rapid turns, all displaced replies, corrections and side conditions.

These preparations use historical optical cues and ordinary carry revisions. The new motor and its predictors are frozen on transfer. No independent claim of online adaptation, full games, performance against changed later opponent decisions or equipment transfer. No hardware, roster, launcher, opponent, referee or standard player changes.

## Reproduction

Use branch table-tennis at 777098c8f6d93bbb4b7ed20e516b4257f662f0c7 plus the CL1960, CL1962 and CL1964 sources and products. About 213 CPU seconds including acquisition, rolls, scoring and four passing tests, excluding inspections. Retain plans and use a separate copy without generated files for regeneration. Timing changes hashes. The transfer plan checks the exact original practice log hashes. Regenerate transfer from those originals, or compare separately regenerated practice logs with timing removed before refreshing those pins and the corresponding plan digest in a scratch copy.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1969_rally_canopy/files.sha256
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_canopy.py

# Regeneration only
for part in teacher pilot calibrate transfer live score
do
  taskset -c 2 .venv/bin/python -m "scripts.continual.rally_canopy_$part"
done
```
