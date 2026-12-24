# CL916 · Smoother recovery cost 17 returns

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/smooth_recovery.py) · [Scoring](../../scripts/continual/smooth_recovery_score.py) · [Results](results.json) · [Tests](../../tests/test_smooth_recovery.py)

**Keep the movement result for further research. Retain the previous player as the performance reference.** The first recovery had lower peak jerk on 23 of 24 launches. The median fell 26.6%. The player made 96 of the baseline's 113 returns, 85% against the required 90%. It lengthened two games and shortened seven. Removing its best gain left a loss of 26. Both players finished with median three, best 14 and no opening misses.

## Intervention

Measure each joint's actual five-cycle average speeds on [earlier CL909 recoveries](../cl909_intercept_games/README.md). Use their individual 95th percentiles as limits on commanded return travel and smooth the increments with a four-cycle average, preserving displacement if uninterrupted. The original task-specific trigger and destination are still supplied. A new cue interrupts recovery. The incoming forecast, optical learning and acquired direct stroke are unchanged.

Start each game with the optical evidence accumulated by [CL914 carry](../cl914_stroke_replication/README.md) through the preceding game. Update within that game. The alternatives share the same starting memory and differ in the first command at recovery onset in every pair. Both commands and native scoring were replayed. Each game ran to arm failure. These paired tests cannot estimate the behavior of a new player carrying its own updates across the full roster.

## Actual joint motion

Compute third differences of the observed joint angles at 60 Hz. Include the transition into recovery and all cycles to the next cue or point end. Report the peak norm per recovery and the largest absolute joint error against the initial reference at each next cue. Count a reversal when both displacements exceed .001 rad. Average full-game rates equally by game.

| Measure | Usual | Smooth |
|---|---:|---:|
| First matched recovery median peak jerk, rad/s³ | 9,960 | 7,315 |
| First recovery median peak single-joint speed, rad/s | 3.28 | 2.91 |
| First recovery median reversals | 13.5 | 8 |
| First recovery median error at next cue, rad | .000507 | .000507 |
| All recovery peaks, median / worst, rad/s³ | 9,508 / 15,109 | 6,974 / 10,770 |
| All recovery worst single-joint speed, rad/s | 4.86 | 4.38 |
| All cues, 95th percentile / worst error, rad | .00053 / .00650 | .00085 / .01904 |
| Full game RMS jerk / RMS speed, 1/s² | 980 | 772 |
| Full game reversals/s | 7.41 | 5.16 |

The 24 first recoveries share their prehistory. The full samples have 114 versus 97 recoveries and 113 versus 96 next cues. All 11 games with one or two baseline returns had unchanged scores. All seven shortened games still reached at least four. Later forecasts diverged as the opponent reacted. The largest cue error increased, but these results do not identify that as the cause of the losses.

The opponent answered all 96 legal returns with no alternate selections. Three endings involved the ball hitting the wrist camera mount, two foot and one board, compared with three foot contacts on baseline. Other endings were ten floor, nine out and two own half. No speed or clearance fault was recorded. The study cannot certify arm clearance or real servo smoothness. Policy p99 was .97 ms with one missed deadline out of 12,784. The full loop missed 2,601, p99 48.95 ms. Concurrent simulation load differed between studies.

Use a disposable checkout and the CL914 environment with the committed previous games. Recorded CPU 427.41 seconds.

```sh
python -m scripts.continual.native_batch smooth_recovery 0 1 2 3
python -m scripts.continual.native_batch smooth_recovery 4 5 6 7
python -m scripts.continual.smooth_recovery_score
```
