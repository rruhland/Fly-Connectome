# CL1744 · Earlier movement errors discouraged two useful changes in full rallies

**Keep the ordinary player.** The new learner carried an estimate of uncertainty between games. It earned 203 legal returns across 48 complete starts. Resetting that estimate earned 213, freezing it earned 213 and the original controller earned 228. Of the ten returns lost to the matched controls, one was lost on the first changed stroke and nine were lost later. Two trajectories accounted for the entire difference.

[Protocol](PROTOCOL.md) · [Direct controller](../../scripts/continual/forecast_competition.py) · [Native experiment](../../scripts/continual/forecast_competition_native.py) · [Eight new games and archive assignments](branches.json.gz) · [Scoring](../../scripts/continual/forecast_competition_score.py) · [Results by start](results.json) · [Tests](../../tests/test_forecast_competition.py) · [Hashes](files.sha256)

## Why play to the end?

[CL1732](../cl1732_moving_pairs/README.md) gained one return on isolated approaches, with identical awards after freezing or resetting its added memory. Such comparisons cannot see how changed placement alters a reactive reply. [CL1574](../cl1574_packet_reply/README.md) gained three immediate and nineteen subsequent awards on four selected starts with restored histories. Here each learner experienced its own full games in order. One observation can affect later decisions even when the arm faults.

On each approach retrieve the direct five-joint movement for the camera forecast four reads after the cue. Preserve the issued four writes and reconcile over four more. Compare its integrated reference displacement through write twelve to that recalled from the later visible arrival. Accumulate the five-by-five second moment of that difference, from an isotropic prior of five samples at .4 stride RMS. This labels a revised movement prediction. It does not establish that the revised movement would win.

At the four-read decision, compare the raw proposal to the ordinary rolling response in those same joint coordinates. Select the raw movement if squared Mahalanobis distance exceeds 9.236 and the cue followed at most four consecutive inward packets. The later label has yet to arrive. No rollouts or teacher in the decision. Retain the assisted cues, CL908 practiced motor, command limits and recovery.

## Two 24-start schedules

All three intervention arms begin each launch with empty ordinary optical gain and learn that scalar within the game. Only the uncertainty estimate differs. The original keeps learning its scalar across starts. Comparing with original therefore includes the effect of resetting scalar memory. Each schedule starts from scratch. All launches are previously inspected simulation development cases.

| Schedule and controller | First | First six | Total | Median | Short histories | Raw chosen | Final faults after contact |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL914 original | 4 | 15 | 113 | 3 | — | — | 11 |
| CL914 carry uncertainty | 4 | 17 | 97 | 3 | 7 | 1 | 7 |
| CL914 reset or fixed | 4 | 17 | 97 | 3 | 7 | 1 | 7 |
| CL1102 original | 2 | 15 | 115 | 3.5 | — | — | 9 |
| CL1102 carry uncertainty | 2 | 15 | 106 | 3.5 | 7 | 0 | 9 |
| CL1102 reset or fixed | 2 | 15 | 116 | 4 | 9 | 2 | 10 |

Every player returned every opening. No opponent fallback. One opponent miss against carry on CL1102 start 5794 preserved the score of three. The next serve added zero and that run reached eight before arm failure. All other runs lasted one point. Short histories and labels in the results count the extra check only, which the original lacks.

- On CL914 all three intervention players issued identical commands. Against original, carry lengthened one game by two and lost eighteen across five shorter games. One immediate save on 12364 and one displaced win on 8139. Removing the largest gain leaves −18.
- On CL1102 carry gained four and lost thirteen against original, all downstream. Removing the largest gain leaves −13. Against reset and fixed it lost ten, with zero gains. Both controls matched each other throughout.

## What did earlier games teach?

[Follow-up](AUDIT.md) · [Removal code](../../scripts/continual/forecast_competition_deletion.py) · [Scores](deletions.json) · [Command replay](../../scripts/continual/forecast_competition_replay.py) · [Independent witnesses](witness.json)

Both disagreements with matched controls began four reads after the third cue. Scores above 9.236 caused substitution. The same two raw proposals were closer to the later lesson, reducing Euclidean displacement error from 1.414 to .351 and 1.460 to .191 normalized strides.

| Launch | Earlier lessons | Carry | Reset | Fixed | Keep only short histories | Keep only long histories | Carry vs reset returns |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5794 | 53 | 6.07 | 12.95 | 10.55 | 13.77 from 2 | 5.92 from 51 | 8 vs 10 |
| 5031 | 62 | 5.36 | 13.70 | 10.87 | 15.84 from 3 | 5.15 from 59 | 2 vs 10 |

At 5794 both movements earned the third award. At 5031 only the raw proposal did. The many lessons from opportunities where substitution was disabled sufficed to suppress both switches. Retaining only earlier wins or only failures also suppressed both. Removing any one launch's previous samples kept both scores below threshold. Rotating the axes of the stored errors two places restored both decisions. The prior alone did so too. These are diagnostic deletions on fixed histories. They provide no evidence that training only on short histories improves on freezing. To test useful learning, collect additional evidence at the actual age of the camera track while leaving the original scalar learner intact.

## Motion and verification

Full-game sums per second use the five controlled joints at 60 Hz. Rapid turns count another reversal within three reads with adjacent increments exceeding .001. No rapid command turns occurred. Motion varied with game length and opponent trajectory. Speeds differed.

| Schedule and controller | Command variation | Measured velocity variation | Rapid measured turns | RMS speed rad/s | RMS jerk per speed s⁻² |
|---|---:|---:|---:|---:|---:|
| CL914 original | 5.29 | 32.18 | 3.38 | 1.113 | 944 |
| CL914 all interventions | 5.15 | 31.34 | 3.26 | 1.095 | 946 |
| CL1102 original | 5.31 | 32.09 | 3.42 | 1.118 | 940 |
| CL1102 carry | 5.30 | 31.92 | 3.32 | 1.116 | 938 |
| CL1102 reset or fixed | 5.40 | 32.53 | 3.38 | 1.135 | 933 |

Reissued 111,692 commands including both original schedules. Measured every decision before updating. Reused a native trajectory only when launch and entire command history matched on the public receipts, encoders, references and camera feeds. A mismatch required restarting from launch with live simulated vision and TT2260. Independent native command replay also confirmed all 1,536 joint readings, placements and event digests of the two new 5031 trajectories. Replay reached its launch cutoff before 5794. Six new games lack this second physical replay. No deployment, timing, hardware or qualification claim.

## Reproduce

Use the committed records for tests. Regenerate in a disposable checkout with the four generated data files absent. Witness paths in this archive were made relative to the repository. CPU-dependent cutoffs may change the number completed. One numerical thread. CPU seconds including startup and shutdown were 131.50 for play and archive matching, 13.37 scoring, 37.11 native verification, 1.83 deletions and 1.38 for eight tests. Total 185.19 excluding brief inspections and hashing.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1744_forecast_competition/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_forecast_competition.py
# Regeneration
(ulimit -t 195 && taskset -c 3 .venv/bin/python -m scripts.continual.forecast_competition_native)
taskset -c 3 .venv/bin/python -m scripts.continual.forecast_competition_score
(ulimit -t 48 && taskset -c 3 .venv/bin/python -m scripts.continual.forecast_competition_replay)
taskset -c 3 .venv/bin/python -m scripts.continual.forecast_competition_deletion
```
