# CL1687 · A legal return at three heights failed between them

**Keep the original player.** Learning an approach speed for each joint raised contacts from six to nine on 12 selected second replies with unchanged waiting pan. Both approaches earned five legal returns. The best-scoring refit rescued none of the six complete misses at nominal height, even when starting after an earlier half-radian turn in either direction. A second-ranked movement recovered one of those misses at all three test heights in hindsight. It failed on seven consecutive intermediate heights and after a one-count change at the preceding award.

[Protocol](PROTOCOL.md) · [Teacher](../../scripts/continual/rally_transfer.py) · [Native replay](../../scripts/continual/rally_transfer_native.py) · [Scoring](../../scripts/continual/rally_transfer_score.py) · [Trials](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_rally_transfer.py) · [Hashes](files.sha256)

## Which strikes were physically available?

[CL1634](../cl1634_late_meeting/README.md) found half-radian pan errors at two intended meetings. [CL1645](../cl1645_award_pan/README.md) shifted the waiting pan and kept the absolute targets. Here an offline teacher refits the meeting time, position and strike rates **after** the preparation. It estimates the speed available during an approach from prior measured movements. Unlike the cumulative displacement forecast in [CL1681](../cl1681_face_stability/README.md), that estimate constrains the search without integrating predicted joint increments.

Use 5,198 five-axis encoder increments during approaches in the 24 CL909 carry games, disjoint in launch identity from these six openings. The 99.5th percentiles of absolute movement were .0460, .0303, .0195, .0498 and .0451 rad per 60 Hz read. These are typical upper speeds of the practiced motor. They may underestimate feasible motion. The command cap permits .0693 rad per read on all five joints. Refit under those command caps, the learned speeds and the learned speeds assigned two joints away. Convert each result back to the same bounded commands. Begin a four-read smooth ramp at the public cue and retain the CL1634 blend through the strike. Keep CL1634's lag choices of zero or one read, two face orientations and nine landing targets.

Replay the original and alternative opponent response on each selected CL1623 opening using [CL1645's captures](../cl1645_award_pan/README.md). A common preparation precedes the two replies. Use the ordinary CL908 absolute destination unless its original public projected gap exceeds 55 mm, then select the lowest predicted cost. This historical warning picks all six misses and leaves the other six movements unchanged on this inspected set. All three refits and the translated CL1634 comparison share the warning. The solver uses the public forecast, earlier joint reference, changed reference and fitted optical arm. Native state is confined to the evaluator. The early turn is an assigned intervention. The learned speeds are fixed during this comparison.

## Native second replies

Each triple gives legal replies at original height, then −1 and +1 mm at the cue. Parentheses count wins at all three heights. Each cell covers the same 12 branches with fixed recorded optics. The original controls reproduced every nominal encoder history and award. The callback and independent command replay agreed across all 1,188 tests, including diagnostic alternatives.

| Early pan | Ordinary | Translated | Command caps | Learned speeds | Rotated speeds |
|---|---|---|---|---|---|
| 0 | 5 / 8 / 9 (5) | 5 / 7 / 7 (5) | 5 / 7 / 7 (5) | 5 / 8 / 8 (5) | 5 / 7 / 7 (5) |
| −.5 rad | 5 / 7 / 7 (5) | 5 / 7 / 7 (5) | 5 / 7 / 7 (5) | 5 / 9 / 8 (5) | 5 / 7 / 7 (5) |
| +.5 rad | 6 / 8 / 9 (6) | 6 / 7 / 7 (6) | 6 / 7 / 7 (6) | 6 / 8 / 9 (6) | 6 / 7 / 7 (6) |

The extra nominal award at +.5 is CL1645's existing 12062 contact repair, shared with every control. Relative to ordinary at the same pan the learned refit displaced one +1 mm win at zero, gained two low and one high win at −.5, and tied every award at +.5. Against unshifted ordinary, −.5 with the learned refit gained two and lost two across all heights. Removing the warning and always taking the best learned fit produced five nominal wins and four stable wins at every preparation, losing one prior stable return.

Motion averages use one tick before the prior award through the shortest shared nominal approach for each branch. Variation sums absolute changes over five joints. Rapid turns follow another direction reversal within three ticks on one axis, with both increments above .001 in magnitude. Speeds differed.

| Movement | Command variation | Velocity variation, rad/s | Rapid measured turns | RMS speed, rad/s | RMS jerk / speed, s⁻² |
|---|---:|---:|---:|---:|---:|
| Ordinary, no turn | 3.26 | 23.13 | .83 | .883 | 711 |
| Learned, no turn | 3.29 | 22.41 | .75 | .906 | 674 |
| Learned, −.5 | 4.76 | 30.89 | 2.67 | 1.048 | 665 |
| Learned, +.5 | 4.84 | 31.95 | 2.25 | 1.023 | 656 |

None of these four had rapid command reversals. Earlier fixed turns already displaced wins elsewhere in [CL1650](../cl1650_pan_transfer/README.md).

## Two selected alternatives from launch

[Follow-up plan](REISSUE.md) · [Reissue](../../scripts/continual/rally_transfer_reissue.py) · [Native events](reissue.json)

Keep the best fit for each of the three lateral targets and rank those by model score within each budget. Only two alternatives rescued a complete miss at nominal height. Both ranked second. Replaying from launch through the second arm award or termination confirmed those scores, both ordinary siblings and the first-ranked learned control on 11882. Each used the same earlier pan for both continuations of an opening. The serve scored zero.

- **11882, −.5 rad.** The learned second choice struck at 75.886 mm on a 76 mm blade. All three initial heights earned a return. The first choice struck at 70.109 mm, hit the net at nominal height and won both shifts.
- **10669, +.5 rad.** The command-cap second choice struck at 75.913 mm and landed legally after grazing the net. Both shifts failed. The ordinary ending had missed at nominal and won both shifts.

Following [CL1673](../cl1673_pan_disturbance/README.md), displace the 11882 pan reference for one read and cancel on the next. Repeat both signs at the earlier public award and separately two reads before the rounded meeting. This adds 12 reissues. Each incoming event history through the cue matched. A negative count at the award turned the learned second choice into a net strike landing on the arm's half. A positive count restored the first choice and kept the second legal. Both late changes preserved the undisturbed results. The recorded pan differences for those two late interventions on each fitted movement were below 3 × 10⁻¹² counts over the compared intervals. That test barely changed measured pan. The sibling stayed legal in all four tests.

## Which heights did we miss?

[Grid plan](HEIGHTS.md) · [Native sweep](../../scripts/continual/rally_transfer_heights.py) · [Outcomes](heights.json) · [Plot](../../scripts/continual/rally_transfer_plot.py)

![Seven approaches at 41 incoming heights, showing consecutive losses between the three originally checked heights](heights.svg)

Test the original movements again without pan disturbances at 41 incoming heights, each 50 μm apart. Ordinary on 11882 missed all 41. The learned second choice scored 34, failing from +50 to +350 μm inclusive. Its first choice scored 26. The command-cap alternative on 10669 won only at zero against 23 wins for ordinary. Both ordinary siblings won all 41, so the paired counts match each candidate's own tally. All grid points are correlated simulations. They give no estimate of real error frequencies. A three-height winner can still be sensitive inside the tested range.

The teacher, selected replay histories and hindsight alternatives support an investigation of reach. There is no evidence here of online improvement, a direct playable policy, new full games or qualification. Prioritize the 11882 pair for testing whether an earlier public movement can leave room for both finishes without increasing rapid turns. Check the whole height interval and signed preparation changes before treating either as a robust example. Test any rule on unselected openings with active optics and prior wins before relying on it.

## Reproduction

Run from the repository root. CPU seconds including children were 75.14 for native trials, 1.39 for scoring, 53.87 for reissue, 27.84 for the grid, .37 for plotting and 3.06 for eight final tests. These total 161.67. Preliminary tests and plot preview added 4.50, excluding brief data inspection and hashing. Use a disposable checkout for regeneration. Remove only the generated outputs in that copy. Reissue and grid pin the original trials, which include variable timing fields. Keep the committed parent trials for these checks or regenerate each stage independently from its committed parents.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1687_rally_transfer/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_transfer.py
# Independent regeneration in disposable copies
(ulimit -t 176 && taskset -c 3 .venv/bin/python -m scripts.continual.rally_transfer_native)
taskset -c 3 .venv/bin/python -m scripts.continual.rally_transfer_score
(ulimit -t 95 && taskset -c 3 .venv/bin/python -m scripts.continual.rally_transfer_reissue)
(ulimit -t 44 && taskset -c 3 .venv/bin/python -m scripts.continual.rally_transfer_heights)
taskset -c 3 .venv/bin/python -m scripts.continual.rally_transfer_plot
```
