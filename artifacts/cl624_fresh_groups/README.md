# CL624 · Fresh starts and new joint response groups

[Protocol](PROTOCOL.md) · [Allocation](../tt2424_cl624_roster/allocation.json) · [Active run](../../scripts/continual/fresh_groups.py) · [Matched trials](../../scripts/continual/group_transfer.py) · [Scorer](../../scripts/continual/group_transfer_score.py) · [Tests](../../tests/test_group_transfer.py) · [Results](results.json)

## Active baseline

The [CL488](../cl488_fresh_revision/README.md) assisted player carried optical memory through 24 new complete starts, totaling 81 returns. Median 2.5, best 11, two immediate failures. It scored 37 in the first half and 44 in the second. Individual scores were 4, 1, 11, 3, 0, 1, 2, 3, 2, 7, 2, 1, 8, 3, 3, 3, 2, 6, 8, 2, 0, 1, 1, 7. Of 24 final failures, 15 involved paddle contact, including both immediate faults. Nine missed the ball. This measures variation on new launches with an unchanged player. The joint grouping algorithm below did not play these games.

## Matched transfer

Use all 105 opportunities from the active player. Reissue native movements under different command interfaces, starting after six common commands. All five encoders are visible. Change the membership of both groups, the size of every command gain and the assignments of the four practice shots from CL510. Some of those practice shots also appeared in development. Use [CL623](../cl623_factor_recall/README.md) without tuning. Earlier attempts in the test set do not enter the bank. Each test movement starts at a known command reference, and within it the gain estimate updates from issued commands and observed motion. Reference positions after the change remain hidden. Gains are synthetic and constant for the rest of that movement. Test the complementary combination E and one familiar combination on each input.

The two unplayable initial feeds were replaced at zero without awarding a return. Each final fault ended its streak. Ten final shots landed on the arm's own half, including both immediate faults. They are a distinct target for improving the ordinary player. The matched challenge measures recovery from command changes. It cannot establish a new active median.

| Readout | Familiar legal | E legal | E gain error, write four | E saves / losses for learned four vs row |
|---|---:|---:|---:|---:|
| Unperturbed | 81 | 81 | – | 4 / 6 |
| Independent online estimate | 73 | 80 | 0.272 | 6 / 7 |
| Whole after three | 80 | 72 | 0.252 | 11 / 4 |
| Whole after four | 79 | 68 | 0.269 | 15 / 4 |
| Learned after three | 80 | 72 | 0.252 | 11 / 4 |
| Learned after four | 78 | 79 | 0.224 | 0 / 0 |
| Individual memories | 71 | 75 | 0.312 | 8 / 4 |
| Rotated groups | 81 | 76 | 0.274 | 8 / 5 |

| Stream | Generating pair | Most likely groups after four | Probability | E legal, learned / whole / separate |
|---|---|---|---:|---:|
| 0 | 0,2 | 0,1,2,4 and 3 | 0.147 | 18 / 15 / 17 |
| 1 | 0,3 | 0,3 and 1,2,4 | 0.323 | 18 / 15 / 17 |
| 2 | 1,4 | 0,2,3 and 1,4 | 0.389 | 26 / 27 / 27 |
| 3 | 2,4 | 0,3 and 1 and 2,4 | 0.345 | 17 / 11 / 14 |

**The preregistered test failed.** On E, learned grouping gained five and six returns in the two halves against whole with four and nine overall after dropping the best start. It reduced gain error over all five axes on average. Against independent estimation without memory it saved six and displaced seven. Exact group recovery held in two of four streams. In stream 2, correct recovery lowered early error from .227 to .153 against whole with four but cost a return. The familiar count dropped by two versus the previous bank, at the retention limit. Stop tuning this readout on this set. The useful finding is a reduction in negative transfer from binding unrelated responses together. The case for using it over a simpler estimator remains open.

**Exploratory finding on mistakes.** The last lesson failed in streams 0 and 1. Those were the only two practice faults out of 16. On E, comparing these two banks before and after retaining the failed attempts gives 32 to 36 legal on 47 opportunities, six saves and two displaced. Familiar counts fell from 33 to 32. Independent online estimation made 36 on E. Failure was an outcome of the movement, never an input to storage. The result shows how to use encoder evidence from a failure. It does not establish an advantage of failure over success or of feedback about reward.

## Checks

The active replay reconstructed the 24 games from commands and independent feeds. The opponent replied to all 81 legal returns. Under the existing thresholds, changes in lateral position, depth, pace, angle, rise and spin occurred 32, 48, 47, 21, 28 and 43 times. There were 55 multi-axis and 27 consecutive changes. Two selections used an alternate index. Rebound search found reachable options in 26 of 64 searches. This leaves full coverage and reliability open. Policy p99 was .87 ms, whole loop p99 35.98 ms with 1,385 of 11,287 ticks above 16.67 ms in simulation. In the separate matched trial 8,059 learned readout calls had median .112 ms, p99 2.73 ms and peak 14.49 ms, excluding grouping, perception and transport.

The original strict left/right check stopped worker 1 at launch 4526, leg 6. Contact x was +.027 mm and the ball center at the completed physics step was −.740 mm. The full record contains both. The native cut reports the ball center. [The rerun](../../scripts/continual/group_centerline.py) allows opposite signs only within one millimeter when the reported side matches the ball center. It still requires the original legal and contact flags. Recorded nominal landing centers for all 19 wins in this worker matched full-game coordinates to within 7e−12 m. No cases dropped or controller changes. All short trials used the independent native tape replay. Recorded CPU time 796.05 s for completed runs, excluding the aborted worker. Primary designed, implemented and verified this test.

Use CL510 settings. The allocation is already sealed. For the original draw use `python -m scripts.continual.fresh_groups allocate` in the pre-allocation state. For the remaining stages use the supplied allocation.

```sh
python -m scripts.continual.fresh_groups live
python -m scripts.continual.fresh_groups replay
python -m scripts.continual.native_batch group_transfer 0 1 2 3
python -m scripts.continual.native_batch group_transfer 4 6 7
python -m scripts.continual.group_centerline 1
python -m scripts.continual.group_centerline score
```
