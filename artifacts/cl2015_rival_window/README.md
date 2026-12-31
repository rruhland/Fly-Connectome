# CL2015 · A brief increase in drive on near-center approaches

**Advance only the fixed pulse with a short-approach offset to a complete-game comparison.** On 18 selected wide strokes in two [CL2000](../cl2000_rival_pressure/README.md) pressure histories, legal returns rose from six to ten and returns surviving both height changes rose from six to nine. No prior nominal or stable win was displaced. The gains came from four games. Removing the best game from each history leaves zero and two extra returns respectively. Measured jerk per speed rose on both. Updating pulse strength added no pressure wins.

These are historical local interventions. The lateral range, time split and combination were chosen after inspecting these records. Both histories use assisted ball observations and an extra overhead camera. The comparison establishes neither a game score nor a benefit from continued learning.

[Initial protocol](PROTOCOL.md) · [Near-center subset](MEDIAL.md) · [Timing](CLOCK.md) · [Offset](OFFSET.md) · [Final comparison](BLEND.md) · [Scores](summary.json) · [Command replay](reissue.json)

## Final comparison

The [player](../../scripts/continual/rival_window_player.py) retains the existing pressure or settled drive unless the selected branch is wide, no revision is pending, and the public lateral forecast has magnitude below .18 m. Below .40 s to the forecast plane it first applies a learned inward and upward adjustment. It then adds the brief rate change on both sides of that time boundary. The adjusted meeting must fall strictly between 9 and 41 reads. The fixed amplitude is .657 of the acquired change. These five direct rates keep the existing ±.80 normalized limits. The inherited motor and its own memory remain active.

Each cell below gives nominal / stable legal returns from [the same starting states](blend.json.gz). Stable requires success at the recorded ball height and at both −1 and +1 mm, replaying the nominal commands. Every role retained all original nominal and stable awards in this comparison.

| Archived history | Cues | With offset | Original | Fixed | Reset each game | Carried |
|---|---:|---:|---:|---:|---:|---:|
| CL2000 earlier | 8 | 2 | 3 / 3 | 4 / 4 | 4 / 4 | 4 / 4 |
| CL2000 next | 10 | 2 | 3 / 3 | 6 / 5 | 6 / 4 | 6 / 5 |
| [CL1993 settle](../cl1993_rival_confirm/README.md) | 6 | 3 | 2 / 2 | 3 / 2 | 3 / 2 | 4 / 3 |
| [CL1987 settle](../cl1987_rival_settle/README.md), prior | 4 | 1 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |

* Fixed saved earlier game 0, turn 11 and next games 3, 7 and 20 on turns 3, 11 and 5. All were point zero. Three used only the brief pulse. Game 20 used the offset. In the first five eligible cues in each pressure history, legal returns rose from two to three and one to three.
* CL1993 repeated the game 3 save. In both histories that shot lost its previous +1 mm award while gaining nominal and −1 mm awards. Carry also saved CL1993 game 20. The extra gain disappears when that one game is omitted. CL1987 first entered at the final comparison and added no win.
* The 28 cues contain only 21 distinct six-value forecasts, with five shared by next and CL1993 and two shared by earlier and CL1987. The five fixed saves represent four forecasts. Even different forecasts can share the same original launch. Count these as paired development observations.
* The [reissue](../../scripts/continual/rival_window_reissue.py) replayed the public records of 24 + 24 pressure games. It matched the fixed intervention exactly on 186 + 247 five-axis command ticks and checked original requests, samples, trial metadata and carry states. Additional writes on a changed swing beyond its local comparison boundary were skipped. Recorded frames cannot establish the effect on the opponent, the next ball or recovery.

## Why limit the change?

The [first test](../../scripts/continual/rival_window_trial.py) used every eligible wide cue. Paired successes from [CL1976](../cl1976_rival_lattice/README.md) taught a joint speed direction for more forward speed, lift and depth. A smooth earlier counter-movement balances the added velocity through the expected meeting before clipping. The brief pulse reaches its plateau 2.75 reads early vs 4.75 for the broad pulse. Reverse negates the carried broad pulse. Brief here uses carried amplitude.

Each cell gives nominal / stable, then nominal gains and displacements against the local original. Two original native wins were stopped by the local guard, earlier game 23 turn 3 and next game 5 turn 7. The next carried broad gain includes the latter, leaving one rescue of a genuine loss there. Neither stopped cue is in the final subset.

| All eligible cues | [Earlier, 53](earlier.json.gz) | [Next, 52](next.json.gz) | [Settle, 32](settle.json.gz) |
|---|---:|---:|---:|
| Original | 41 / 38 | 40 / 36 | 26 / 26 |
| Fixed | 40 / 37 (+1 −2) | 42 / 36 (+3 −1) | 27 / 26 (+1 −0) |
| Reset | 40 / 38 (+1 −2) | 42 / 37 (+2 −0) | 27 / 26 (+1 −0) |
| Carried | 40 / 38 (+1 −2) | 42 / 37 (+2 −0) | 27 / 24 (+1 −0) |
| Reverse | 38 / 35 (+1 −4) | 43 / 38 (+3 −0) | 24 / 17 (+2 −4) |
| Brief | 40 / 38 (+2 −3) | 42 / 36 (+4 −2) | 27 / 23 (+1 −0) |

The [memory](../../scripts/continual/rival_window.py) predicts a departure depth proxy from seven features with a regularized linear fit. The target extrapolates the first visible outgoing packet before the net, within 75 reads. The audit checks that it preceded the next cue. No update occurs without a packet. More predicted depth reduces amplitude. Carried and reset see only preceding outcomes of the original recorded player. Neither learns from its own altered trajectory.

| History | Visible | Mean absolute proxy error, fixed → carried | First five nominal, original → carried |
|---|---:|---:|---:|
| Earlier | 47 / 53 | 228 → 210 mm | 4 → 4 |
| Next | 49 / 52 | 234 → 221 mm | 3 → 4 |
| Settle | 30 / 32 | 248 → 247 mm | 4 → 5 |

A small decrease in prediction error produced no nominal advantage over fixed or reset on any full panel. The broad approach failed its movement criterion on earlier and its stability criterion on settle.

## Exploratory changes on the selected subset

At closest approach or contact the ball was inward of the blade on all 24 cases and higher on 21. Median inward gaps were 47, 44 and 23 mm. The [offset fit](../../scripts/continual/rival_window_offset.py) uses earlier CL1976 paired contacts for geometry and legal exits for velocity. Native measurements are confined to offline practice and grading. A separate hindsight check found some nominal success among 63 earlier perturbations on 4, 6 and 4 cases respectively. That search applies only to its own 63 choices.

| Nominal / stable | Earlier, 8 | Next, 10 | Settle, 6 |
|---|---:|---:|---:|
| Original | 3 / 3 | 3 / 3 | 2 / 2 |
| Brief alone | 4 / 4 | 5 / 4 | 3 / 2 |
| [Low drive](medial.json.gz) | 4 / 2 | 2 / 2 | 2 / 2 |
| Low plus broad pulse | 3 / 3 | 3 / 3 | 2 / 2 |
| Rejoin ordinary | 1 / 0 | 0 / 0 | 0 / 0 |
| Low below .50 s, otherwise rejoin | 5 / 2 | 2 / 2 | 2 / 2 |
| [Offset alone](offset.json.gz) | 3 / 3 | 5 / 5 | 3 / 3 |
| Offset plus brief at every time | 3 / 3 | 5 / 5 | 4 / 4 |
| Reverse offset | 2 / 2 | 3 / 3 | 2 / 2 |
| Vertical target alone | 4 / 3 | 4 / 4 | 3 / 2 |

Rejoining displaced all eight nominal wins. Low and the .50 s rule each displaced one on next. Reversing the offset displaced one on earlier. The other changes in this table displaced no nominal wins. The [summary](summary.json) lists every changed index and both shifted totals by control.

## Movement and limits

Matched 60 Hz prefixes across the four final controls end at the shortest available comparison, bounded by original contact, recovery or 46 reads. Entries give original → fixed. Speed is RMS over five axes. Issued rates are normalized and measured speed is in simulated rad/s. Jerk is normalized by speed in s⁻². A rapid turn repeats a reversal on the same joint within three reads.

| History | Issued speed | Issued jerk / speed | Measured speed | Measured jerk / speed | Measured rapid turns/s |
|---|---:|---:|---:|---:|---:|
| Earlier | .278 → .287 | 616 → 648 | 1.707 → 1.728 | 860 → 909 | 2.02 → 3.37 |
| Next | .292 → .302 | 550 → 574 | 1.709 → 1.732 | 779 → 817 | 1.33 → 1.06 |
| Settle | .270 → .287 | 606 → 635 | 1.634 → 1.678 | 894 → 923 | 2.95 → 1.48 |
| Prior | .282 → .294 | 571 → 580 | 1.689 → 1.724 | 781 → 787 | 0 → 0 |

Issued rapid turns were zero throughout this table. Measured jerk per speed rose in every history. Check complete motion, independent clearance and recovery in responsive games before any promotion. Use the timing fallback in `rival_window_player` for extended players. An exactly centered wide forecast would lack a signed side and the command function would reject it. This case did not occur here. No evidence of physical readiness, new scoring qualification or transferable online learning follows.

## Reproduction

From the repository root in the [CL1725 environment](../cl1725_preparation_effect/README.md), check the [manifest](files.sha256) and run the [tests](../../tests/test_rival_window.py). These recompute the summaries, verify embedded pins, check observation order and test movement boundaries.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
sha256sum --check artifacts/cl2015_rival_window/files.sha256
taskset -c 1 .venv/bin/python -m pytest -q tests/test_rival_window.py
```

To regenerate, use an isolated checkout with the earlier artifacts, the five protocol files and no generated CL2015 JSON or compressed JSON files. Keep the same environment. Timings and resulting archive hashes can vary.

```sh
for panel in earlier next settle
do
    taskset -c 1 .venv/bin/python -m scripts.continual.rival_window_trial "$panel" || exit 1
done
for stage in medial offset blend score reissue
do
    taskset -c 1 .venv/bin/python -m "scripts.continual.rival_window_${stage}" || exit 1
done
taskset -c 1 .venv/bin/python -m pytest -q tests/test_rival_window.py
```

The saved runs record 215.70 CPU seconds through scoring and 7.78 for reissue, 223.48 total excluding tests, inspection and verification reruns. The 3,246 guarded grades count distinct commands within each initial trial and all later local comparisons across three heights. The additional 24 × 63 hindsight evaluations are separate. No change to standard players, hardware, launcher, settings or reserved trials.
