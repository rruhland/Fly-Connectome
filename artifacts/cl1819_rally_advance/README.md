# CL1819 · Correct the movement when incoming speed changes

[Plan](PROTOCOL.md) · [Camera learner](../../scripts/continual/rally_advance.py) · [Native run](../../scripts/continual/rally_advance_native.py) · [Records](records.json.gz) · [Scores](results.json) · [Checksums](files.sha256)

**Responding immediately to a revised speed estimate increased the median from five to seven on a historical panel.** The raw player earned 170 legal returns vs 144 with fixed early preparation and 130 ordinary. Updating the new camera calibration earned 149, freezing it earned 177. None passed the complete comparison. The raw player had more rapid reversals and higher absolute jerk across entire games. Keep the existing players.

![Full game changes by launch versus fixed early preparation](changes.svg)

## Predeclared cutoff

The original 785 CPU second launch cutoff left **23 complete matched starts**. Game index 21 had already begun before the cutoff, so it finished. All three players reproduced the reference on start 22. No player launched start 23 in this phase. [Original records](cutoff.json.gz).

| Player | Returns | Median | First six | Best |
|---|---:|---:|---:|---:|
| Ordinary | 121 | 5 | 24 | 15 |
| Fixed early preparation | 135 | 5 | 24 | 18 |
| Updated calibration | 140 | 5 | 35 | 15 |
| Frozen calibration | 167 | 5 | 35 | 29 |
| Raw revision | 155 | 7 | 34 | 17 |

A [separately labeled extension](EXTENSION.md) reissued the preceding public histories from each actor's own prior, then played the final start for all three. All 24 were specified before testing. The cutoff comparison is in `results.json` under `cutoff`. The remainder describes the full schedule.

## All 24 starts including the extension

| Player | Successive groups of six | Returns | Median | Best | Later contacts / offers |
|---|---|---:|---:|---:|---:|
| Ordinary | 24, 47, 26, 33 | 130 | 5 | 15 | 118 / 130 |
| Fixed early preparation | 24, 65, 23, 32 | 144 | 5 | 18 | 131 / 144 |
| Updated calibration | 35, 54, 28, 32 | 149 | 6 | 15 | 133 / 149 |
| Frozen calibration | 35, 52, 37, 53 | 177 | 6 | 29 | 160 / 177 |
| Raw revision | 34, 55, 35, 46 | 170 | 7 | 17 | 156 / 170 |

Every player returned all 24 opening offers. The opponent made a legal reply to every legal return with zero fallback. All incoming offers received a cue and 121 of the raw player's 170 follow-ups met the earlier multiple-change criterion. No claim about full physical coverage.

The raw player lengthened seven games and shortened two vs fixed early, gaining 36 and losing ten. The net advantage after dropping the largest gain was 18 vs fixed early and 32 vs ordinary. Frozen retained 13 vs fixed early without the best game, on index 21, where it earned 29 returns vs nine. Updated fell three below fixed early after removing its largest gain.

## Who moved and when

Use the existing [CL1790](../cl1790_fresh_effort/README.md) roster in its original order. The earlier faults and training histories informed this experiment. This is a reused development panel in simulation. Keep its assisted camera tracker, cue, recovery, native stock court, earned-return accounting and reactive TT2260 opponent. Every replacement serve adds zero. Opponent misses preserve the score. The first arm fault ends each game. No qualification, sealed launches, hardware activity or changes to the standard player.

All three new actors inherit fixed early preparation. Only on follow-ups, for the first four reads after the cue, project the previous inward speed one read forward with nominal drag. A current inward speed more than .25 m/s faster than expected can trigger a new estimate. Require adjacent inward observations and a forecast of a future table bounce. Use the current public packet to forecast arrival at y = −1.53 m. The change can occur more than once on a stroke. The assisted tracker can revise its own estimate sharply. A large innovation need not be physical acceleration.

**Raw** retrieves the learned CL908 joint motion using that forecast. **Frozen** corrects it with a ridge fit to the later visible arrival on 18 CL909 practice follow-ups. **Updated** starts with the same fit and keeps learning from its own visible labels through and between games. Inputs are the six forecast coordinates, speed revision, read index and constant. The total weight of all revisions of one arrival is one. Targets require the later inbound packet after the table bounce, including on faults. No missing label becomes a zero. The controller uses public observations and bounded direct joint rates, with no online search, teacher or backpropagation. CL908 uses earlier offline demonstrations.

Preserve issued writes. Spread the accumulated change in prefix travel over the next four reads, subject to the existing bounds. The earlier scalar correction still learns on every eligible label. It acts at the fourth read when the event-based learner has not intervened. In the action records, `advance` identifies active revisions. The inherited `changed` field concerns only the ordinary fourth-read proposal, which can be superseded. Timing practice and the ordinary optical update remain separate from the new calibration.

## One direct save, then different replies

Each new player changed the first command on 12 starts vs fixed early. All three recovered the same one matched loss, and none displaced a win at that stroke. The other 25 of the raw player's 26 net gains came later. On start 0 the initial estimated time to y = −1.53 m was 382.8 ms. The ordinary scalar revision at read four gave 378.6 ms. At read two, raw gave 329.6 ms and both calibrated players 323.7 ms. The later visible estimate was 319.5 ms. All touched. Only the revised players earned the return.

On ten games the first difference was a new velocity revision. These contributed +27 raw, +34 frozen and zero updated. Among seven such cases with wins and another opponent offer on both paths, the next target was identical in all seven. The next actual bounce moved by a median 96 mm on raw. Raw won all seven next offers vs five originally. These later opportunities involved changed physics and potentially changed camera estimates.

The remaining two games, indices 5 and 11, first changed through inherited optical gain. Exchanging only the pre-game scalar statistics and their observation count reproduced the entire other command tape in both directions on all six player pairs. No score is assigned to an unmatched tape. Raw netted −1 across these games, frozen −1 and updated +5. Thus all of updated's net advantage over fixed early came on these two starts.

On the updated player's 12 revised arrivals, 13 revised packets yielded a subsequent visible label. Compare mean absolute errors in lateral position, height and time in units of 30 mm, 30 mm and 10 ms on those same packets. The initial estimate scored 2.059, rolling at read four .527, raw .588, updated .393 and frozen .372. Updated also trailed frozen on the raw and frozen players' own histories. More accurate estimates alone failed to identify the best median. The repeated observations on each history are dependent.

## Motion across all five axes

| Player | Issued variation/s | Measured rapid turns/s | Measured speed RMS, rad/s | Measured jerk RMS, rad/s³ | Jerk/speed, s⁻² |
|---|---:|---:|---:|---:|---:|
| Ordinary | 5.383 | 3.4641 | 1.045 | 1,057 | 1,012 |
| Fixed early | 5.488 | 3.4645 | 1.067 | 1,072 | 1,005 |
| Updated | 5.478 | 3.4385 | 1.067 | 1,067 | 1,001 |
| Frozen | 5.521 | 3.5110 | 1.093 | 1,070 | 979 |
| Raw | 5.556 | 3.5331 | 1.087 | 1,077 | 991 |

No rapid issued turns under the inherited threshold. A rapid turn repeats a reversal on the same joint within three reads, with both adjacent magnitudes above .001. On the 12 matched changed strokes, measured RMS jerk from the first difference to the earlier contact fell 889 → 834 rad/s³ on raw, while RMS speed rose 1.479 → 1.490 rad/s. Whole-game movement includes different later shots. Updated failed the robustness requirement. Frozen failed rapid turns. Raw failed both whole-game motion limits. The median gain deserves a separate test of immediate versus delayed use of the same revision, including the next placement, with improved whole-game motion.

## Checks and reproduction

Reissued 93,995 commands on all five chronological histories, checked each offer independently, and reconstructed optical updates. A complete command match on an identical launch permits reuse of the corresponding trajectory. The experiment needed 34 new native games. A separate native court verified the longest new game on frozen start 21 and both distinct rescues on start 0, including all recorded joint readings, placements and event digests. The other 31 new games lack this second physical replay. The witness prioritizes any direct change of award and the longest games before applying its launch cutoff. The schedule prioritizing the longest was chosen after seeing the 29-return run.

Fifteen tests passed. CPU seconds including startup were 792.35 before cutoff, 99.74 for the extension, 17.18 for scoring, .05 for the chart, 13.65 for placement, 71.69 for witnesses and 7.12 for the final tests. Including a 13.65 s scoring check on the first six games and 8.20 s of preliminary tests, total 1,023.63 s before rounding individual entries. Excludes short exploratory inspections and checksums. Usage accounting unavailable.

[Continuation](../../scripts/continual/rally_advance_finish.py) · [Scoring](../../scripts/continual/rally_advance_score.py) · [Placement check](../../scripts/continual/rally_advance_placement.py) · [Additional plan](FOLLOWUP.md) · [Placement results](placement.json) · [Chart code](../../scripts/continual/rally_advance_chart.py) · [Court check](../../scripts/continual/rally_advance_witness.py) · [Witnesses](witness.json) · [Tests](../../tests/test_rally_advance.py)

Run from revision `a9af8da68` plus these additions. Use the pinned historical inputs. For regeneration in a separate copy retain the two plans, starting without generated CL1819 output. Each stage pins its actual inputs. CPU measurements affect hashes and cutoffs. The last argument below sets the witness launch cutoff in CPU seconds after the priority games.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 3 .venv/bin/python -m scripts.continual.rally_advance_native
# Only if the runner stopped before completing the 24 assigned starts
taskset -c 3 .venv/bin/python -m scripts.continual.rally_advance_finish
taskset -c 3 .venv/bin/python -m scripts.continual.rally_advance_score
taskset -c 3 .venv/bin/python -m scripts.continual.rally_advance_chart
taskset -c 3 .venv/bin/python -m scripts.continual.rally_advance_placement
taskset -c 3 .venv/bin/python -m scripts.continual.rally_advance_witness 41
```

For the recorded version, verify from the repository root with the same environment.

```sh
sha256sum -c artifacts/cl1819_rally_advance/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_advance.py
```
