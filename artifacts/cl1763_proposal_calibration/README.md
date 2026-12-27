# CL1763 · Protect optical learning when a switch is requested

**Keep the original controller.** On 24 complete native starts, acting on the extra learner's suggestions earned 163 returns. Monitoring its suggestions with the same persistent learning earned 157. Two direct saves survived and the advantage was two returns after removing the best gain. The original still earned 175. Keeping another 34 optical labels over [CL1757](../cl1757_prefix_calibration/README.md) changed which games lasted longer and left the total unchanged.

[Protocol](PROTOCOL.md) · [Transfer check](TRANSFER.md) · [Screen](screen.json) · [Native games](games.json.gz) · [Results](results.json) · [Optical evidence](use.json) · [Witnesses](witness.json) · [Tests](../../tests/test_proposal_calibration.py) · [Hashes](files.sha256)

## Which updates carry forward?

The [player](../../scripts/continual/proposal_calibration.py) learns an optical gain for updates to an arrival prediction. It also gathers early training examples on long camera tracks. When it has at most four consecutive inward observations at a follow-up cue, it can choose a newer camera forecast over the ordinary optical revision. The decision comes four ticks after the cue. Both models continue to learn from every available label within a game. No player reads another's state. The practiced five-joint motor, assisted forecast, cue, recovery, response limits and TT2260 opponent are unchanged.

* **Proposal** executes every requested switch and carries both models through the first request, including its later optical label. Games without requests retain every lesson.
* **Monitor** carries both models by the same rule and always uses the ordinary movement. The two histories can diverge inside a game. Separate training reconstructed identical gain statistics and decision samples at every restart.
* **Divergence** waits for a changed command against the same state's ordinary movement before protecting the gain. This player also carries the entire decision model. All six requests changed writes, and the additional lessons changed no commands on this schedule.

On the [fixed observation screen](../../scripts/continual/proposal_calibration_screen.py), five switches on five CL930 launches and 187 of 199 labels retained cleared the gates of two launches and at least 135 labels. These labels represented 99.86% of squared optical change. The screening trajectories become hypothetical after a different action.

## Playing through the end

[Runner](../../scripts/continual/proposal_calibration_native.py) · [Scoring and command checks](../../scripts/continual/proposal_calibration_score.py)

Use the original CL930 order, serve and opponent. Each start ends at an arm fault. A partner fault keeps the count and the new serve adds zero. The four current players had no scored partner faults or fallback. All earned 15 at first and 38 over five. Each also had one zero game.

| Player | Legal / offered | Median | Terminal faults with contact | Rapid measured turns / s | Speed RMS rad/s | Jerk RMS / speed s⁻² |
|---|---:|---:|---:|---:|---:|---:|
| Original | 175/199 | 4 | 9 | 3.590 | 1.142 | 944 |
| Proposal | 163/187 | 5 | 4 | 3.533 | 1.119 | 955 |
| Monitor | 157/181 | 4 | 6 | 3.534 | 1.124 | 953 |
| Divergence | 163/187 | 5 | 4 | 3.533 | 1.119 | 955 |
| CL1757 early | 163/187 | 5.5 | 5 | 3.496 | 1.120 | 953 |

Command variation per second was 5.51 on proposal and divergence, 5.52 on monitor and 5.57 on original. Measured velocity variation was 33.15, 33.19 and 33.58 respectively. No rapid command turns. Measured rapid turns count a second reversal within three reads on that axis with adjacent magnitudes greater than .001. The movement speeds differ.

Only five games had different commands between proposal and monitor. Both had the same gain on the first changed stroke in each game.

| Launch | First changed stroke | Proposal | Monitor | Original | Immediate outcome |
|---|---:|---:|---:|---:|---|
| 8443 | 8 | 7 | 7 | 7 | Both failed |
| 9405 | 14 | 16 | 13 | 13 | Saved |
| 9817 | 11 | 19 | 20 | 20 | Both legal |
| 10765 | 5 | 6 | 6 | 6 | Both legal |
| 5061 | 3 | 6 | 2 | 2 | Saved |

The saves are the same two seen in [CL1751](../cl1751_track_age/README.md). Proposal gained seven returns and lost one later return against monitor. Against original it gained seven and lost 19, leaving −16 without the best gain. Four games account for all 18 shared losses against original. Launches 4305, 13372, 7345 and 9383 went from 16, 12, 12 and 20 to 10, 9, 10 and 13. No switch was made in any of them. On 4305 the first changed command was at stroke three with gains .95104 and .95545. Both strokes were legal and their later trajectories differed.

![Cumulative return differences across the 24 starts](contributions.svg)

Against CL1757 early, proposal won 12 and displaced 12. On the 19 starts available from CL1751, proposal earned 132, unrestricted teaching 127 and original 135. Removing the strongest gain left zero against unrestricted teaching. The required comparisons with original and CL1757 both failed.

## One observation dominated discarded evidence

[Post hoc accounting](../../scripts/continual/proposal_calibration_use.py) keeps the actual movement and optical histories fixed. Compute the squared size of each weighted forecast change after scaling by 30 mm, 30 mm and 10 ms. Exclude the prior unit in the scalar denominator. This measures weight in the scalar fit. It cannot measure how many returns a label earned.

| Role | Short decisions | Requests | Executed | Optical labels carried | Weight carried | Decision lessons carried |
|---|---:|---:|---:|---:|---:|---:|
| Proposal | 22 | 6 | 6 | 169/187 | 63.98% | 143/161 |
| Monitor | 19 | 5 | 0 | 169/181 | 99.88% | 143/155 |
| Divergence | 22 | 6 | 6 | 169/187 | 63.98% | 161/161 |

Proposal and monitor ended with the same numerator 1307.529, denominator 1380.437 and gain .947185. Proposal discarded 18 optical lessons at restart, including four eventual faults. Monitor discarded 12, including two faults. On 9817, proposal switched at stroke 11 and again at 19. The latter stroke alone accounted for 729.55 of 776.73 discarded units over all games, or 93.93%. Monitor discarded just 1.67 units in total. After 9817, carrying everything on those same histories would have given gains .91350 for proposal and .95518 for monitor. Protection gave .95075 to both. Common learning at restart still shifted later games relative to the original.

## Additional controls and verification

The active fixed gain of one completed the first six CL930 starts before its CPU cutoff. It earned 34 against 38 for original and proposal, with the loss on start five. This partial comparison contains no direct save for either side. On CL909's separate 24 starts, reissued carry earned 159 and fixed gain earned 144 with medians of five each. On CL914 and CL1102 the three new players reproduced every original command without a single request. Scores stayed 113 and 115 over 24 starts each. All panels are historical simulation development cases and provide no fresh qualification, timing or hardware evidence.

Reissue checked 83,463 commands in the main study and 124,534 on the additional panels. Existing games required a matching launch and exact reissue on recorded public observations with receipts and references. All 15 uncovered games restarted from launch with active cameras. [Independent physical replay](../../scripts/continual/proposal_calibration_replay.py) covered three of those new games including both sides of 5061 and the shared loss on 4305. Counts, events and placements matched across 2,218 steps.

## Reproduction

One numerical thread. CPU seconds including startup were 1.93 for screening, 251.95 for active play, 14.68 for scoring and reissue, 37.61 for selected replay, 15.47 for diagnostics, 1.68 for eight tests and .07 for the chart. Total 323.38 before rounding, excluding brief inspections and hashes. Diagnostics include two abandoned attempts to extend short-track movement probes to every stroke and a correction to allow multiple point records. The final diagnostic measures scalar evidence only.

Use saved files for tests. For regeneration use a disposable checkout with the CL1763 JSON and compressed outputs absent. CPU cutoffs can change the completed roster and replay coverage on other machines.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1763_proposal_calibration/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_proposal_calibration.py
# Regeneration
taskset -c 3 .venv/bin/python -m scripts.continual.proposal_calibration_screen
(ulimit -t 278 && taskset -c 3 .venv/bin/python -m scripts.continual.proposal_calibration_native)
(ulimit -t 36 && taskset -c 3 .venv/bin/python -m scripts.continual.proposal_calibration_score)
(ulimit -t 50 && taskset -c 3 .venv/bin/python -m scripts.continual.proposal_calibration_replay 30)
taskset -c 3 .venv/bin/python -m scripts.continual.proposal_calibration_use
taskset -c 3 .venv/bin/python -m scripts.continual.proposal_calibration_plot
```
