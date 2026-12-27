# CL1777 · Can the arm learn when to move before its usual cue?

**Keep the original controller in place. Carry the timing experiment forward in simulation.** Across 48 historical starts, retaining earlier timing lessons earned 271 legal returns. Freezing the practice lessons or resetting to them each game earned 260. The original player earned 228. Earlier lessons changed action on nine starts. Five became longer, four finished with unchanged scores and none became shorter than the frozen or reset version. All eleven extra returns came later in those rallies. The median stayed at four against the frozen and reset controls.

The result is specific to these reused starts. The two direct rescues against the original also worked with the frozen lessons. On the second panel the largest gain outweighed the entire panel improvement. Rapid measured reversals per second improved over the original and worsened slightly against the frozen control. The arm still relies on the assisted camera, original stroke memory and fixed preparation learned in earlier work.

[Plan](PROTOCOL.md) · [Policy](../../scripts/continual/rally_reuse.py) · [Isolated screen](screen.json) · [Whole games](scores.json) · [First differences](credit.json) · [Retained evidence](retention.json) · [Tests](../../tests/test_rally_reuse.py) · [Checksums](files.sha256)

![Cumulative changes in legal returns by start and panel](rallies.svg)

## What the arm learns

[CL1769](../cl1769_broad_table/README.md) compensated for delayed commands yet added no wins over ordinary delivery. Here the arm moves on the original table at ordinary delivery. Each time it gets the ball back, it tries to predict how much sideways motion waiting for the usual cue will require. The question has a two-component signed answer even on a failed return. A cue gives a lesson about the arm's own planned movement, without waiting for a win.

- On the first eligible inward camera packet after an earned receipt, estimate the sustained pan and roll rates using local affine regression over the nearest 32 earlier packets. Start with 159 practice examples from CL909. These have no launch identifiers in common with either test panel.
- Move early when the predicted vector norm exceeds 50.807 mrad per control interval, the upper quartile of practice demand. Otherwise continue waiting. Early actions use the unchanged five-axis CL930 approach with a four-read onset. At the usual cue the movement blends into the CL908 stroke over three reads. The ordinary camera correction remains active. These are bounded joint-rate commands at 60 Hz with the original .8 limit.
- At the cue compute the sustained pan and roll rates the ordinary CL908 decoder would have requested given its current forecast. Store those two values with the earlier packet. Their exact derivation is in the [plan](PROTOCOL.md). The new memory selects when to start moving. The preparation itself always uses the same practice bank. No simulator state, target labels from the future, held-out outcomes, forward search, teacher or backpropagation enters this learning rule.

The original uses its usual cue on every shot. The fixed version uses the timing estimate learned in practice without any new writes. The reset version learns within a game and discards those writes at the next launch. The updating version retains them from the first CL914 launch through the end of CL1102. Each game restores the same ordinary optical gain from the original player's earlier observations within that panel. Every controller can update that gain from its own observations during the game. Only timing memory tests continued adaptation across these starts.

## Screen on fixed histories

The [screen](../../scripts/continual/rally_reuse_screen.py) takes all 228 CL1609 native follow-ups in order. For each, select one of two already measured trajectories beginning at the same first inward reading. Stable here means a legal landing at the original ball height and at ±1 mm under the same commands. These small changes apply only to the screen. The cold control starts without timing examples and keeps the practice threshold. The rotated control shifts all earlier labels including practice by half the current history.

| Timing rule | Early choices | Legal | Stable | Rapid measured turns |
|---|---:|---:|---:|---:|
| Original | 0 | 180 | 166 | 246 |
| Always early | 228 | 183 | 168 | 204 |
| Fixed practice | 36 | 183 | 169 | 231 |
| Reset each launch | 36 | 183 | 169 | 231 |
| Retain lessons | 34 | 183 | 169 | 226 |
| Cold | 30 | 182 | 169 | 235 |
| Rotated | 8 | 180 | 166 | 245 |

All touched 200. Updating changed ten decisions against fixed but matched its legal and stable scores. Both gained three in each measure against the original without displacing a win. Always early displaced one stable win. The screen met the conditions for the active comparison. It gave no score advantage to retaining lessons over freezing them.

## Complete native games

Each new action prompted a full native game from the original serve with live camera readings and the reactive TT2260 opponent. Reuse of an existing game required every command to match on reissue from the controller's own public history. Serving added zero. Each game reached an arm fault. No partner miss, placement fallback or zero-return start occurred. Every version earned 15 returns over the first six CL914 starts. CL1102 opened with 16 for updating and 15 for each other version.

| Starts | Original total / median | Fixed | Reset | Updating | Change vs original without best pair | Change vs fixed or reset without best pair |
|---|---:|---:|---:|---:|---:|---:|
| CL914, 24 | 113 / 3 | 134 / 4.5 | 134 / 4.5 | **141 / 4.5** | +18 | +3 |
| CL1102, 24 | 115 / 3.5 | 126 / 3.5 | 126 / 3.5 | **130 / 3.5** | −11 | +2 |
| Combined, 48 | 228 / 3 | 260 / 4 | 260 / 4 | **271 / 4** | +17 | +7 |

Against the original, 27 starts changed motion. Eight got longer for 61 additional returns. Three got shorter for 18 lost returns. Only two first changes saved the immediate ball on the common incoming trajectory, 10835 and 13998. Neither save required new timing lessons. The other 41 net returns came after the arm and opponent could have changed each other's later shots. For example, 7277 went from four returns to 30 with all three early-movement policies. The three regressions were 8139 from ten to seven, 4913 from 17 to seven, and 3118 from twelve to seven.

## What the earlier launches contributed

For each first changed command, require identical observations through that command, identical earlier commands, and matching opponent contact and incoming bounce. The [credit check](CREDIT.md) compares predictions on that prefix. For all nine differences against fixed, removing all earlier launches reversed the decision and removing only the current game's lessons preserved it. The two controllers had the same immediate result on all nine. The five longer cases are below.

| Start | Leg of first change | Fixed or reset → updating | Updating choice | Later cue demand | Rotations preserving the decision / full prefix |
|---|---:|---:|---|---|---:|
| 7823 | 7 | 8 → 11 | Wait | High | 31 / 31 |
| 6110 | 10 | 12 → 16 | Wait | Low | 11 / 1 |
| 11577 | 4 | 8 → 9 | Wait | High | 31 / 30 |
| 6541 | 2 | 4 → 5 | Start | High | 0 / 0 |
| 4529 | 10 | 11 → 13 | Wait | High | 31 / 0 |

The [secondary check](RETENTION.md) used 31 circular shifts of only the supplementary labels on the observed updating history. The first number counts agreement at that one decision. The second requires every earlier timing choice in that start to agree as well. For 4529 every shift chose to wait on that packet, but all changed an earlier decision. This comparison cannot assign a score to a shifted game. For 6110 dropping the earlier 7823 lesson group alone reversed the decision. For 6541 removing either CL914 launch 0 or 23 reversed it.

Using the frozen or original controller's own earlier packet and label sequences in place of the updating player's reproduced all nine first differences. The substitutions changed just one or two of 271 timing decisions respectively. No special extra lessons from the new longer games appear necessary to explain the first changes. Removing only current-game labels changed one decision at 6110 leg 14. These are observed-prefix checks and do not guarantee a later trajectory after an earlier change.

The signed rate predictor had mean vector error 10.56 mrad per interval on the updating trajectory against 10.53 with fixed practice and 10.48 when reset. It classified 52 high or low demands incorrectly against 53 for each control. Rotating supplementary labels raised mean error to 19.30–21.95 and wrong classifications to 61–69. The three waits that misclassified high demand contributed six of the eleven additional returns. A better prediction of effort alone does not establish that the movement choice benefits play.

## Motion and timing

Measured speed comes from the five public joint positions at successive reads. A reversal requires adjacent increments of opposite sign exceeding .001 in magnitude. Rapid turns repeat on the same joint within three reads. The normalized jerk measure divides RMS jerk by RMS speed. Velocity variation sums the absolute successive changes across all five joints per second. The games can have different durations and incoming balls.

| Version | Measured rapid turns | Rapid / s | RMS rad/s | Variation / s | RMS jerk rad/s³ | Jerk / speed s⁻² | Issued variation / s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 1,648 | 3.399 | 1.115 | 32.14 | 1,051 | 942 | 5.292 |
| Fixed or reset | 1,780 | 3.283 | 1.123 | 32.24 | 1,049 | 934 | 5.327 |
| Updating | 1,844 | 3.300 | 1.134 | 32.63 | 1,056 | 931 | 5.383 |

No version had rapid issued reversals. The terminal fault included a near contact on 20 original, 15 fixed or reset and 16 updating starts. Absolute jerk, RMS speed and variation rose with updating. The [scorer](../../scripts/continual/rally_reuse_score.py) compares rapid turns per second and normalized jerk with the original in its advancement flag. The protocol leaves the motion comparator implicit. Under the conservative requirement to improve or tie **both** the original and frozen controls, updating fails on rapid turns per second. The automatic pooled flag is therefore insufficient. There is no overall smoothness or safe stop claim.

The primary native process retained wall-clock timings on 27,405 of 31,856 newly generated reads. Camera through command took median 5.263 ms and 99th percentile 34.570 ms. The decision alone took .049 and 1.411 ms respectively. The former exceeded a 16.67 ms interval on 3,906 reads and the latter on five. The continuation uses the CL1744 recording path, which drops timing records. These measurements on a shared CPU exclude command delivery and carry no real-time guarantee.

## Verification and budget

[Initial games](games.json.gz) cover 40 starts with paired updating and frozen controls. The cutoff occurred before CL1102 index 16. Original, updating and frozen totals were 182, 223 and 214 with medians 3, 3.5 and 3.5. Removing the best pair left +15 against original and +5 against frozen. Measured rapid rates were 3.391, 3.260 and 3.235 per second respectively. The [extension](EXTENSION.md) completed the remaining eight pairs plus all 48 resets in the [second archive](extension.json.gz). The first run and continuation recorded 523.52 and 97.21 CPU seconds before final serialization.

The [audit](AUDIT.md) reissued all 127,871 controller commands from public inputs and matched each control's earlier effort labels. The 29,139 original, 33,576 updating, 32,578 frozen and 32,578 reset writes reproduced exactly. Tests also compare the protected first cue and every first preparation with the [isolated native interventions](../cl1609_split_pace/README.md) on matching prefixes.

The [first replay](replay.json) verified 26 distinct changed games covering 28,049 commands on a separate native court. Its process measured 349.31 CPU seconds including reissue and shutdown under a 349.26 second target. The [additional verification allowance](WITNESS.md) preserves that ordered queue and starts again at the first unfinished game, CL1102 index 9.

The [supplementary replay](witness.json) matched all seven remaining games and 3,807 commands in 52.60 CPU seconds. In total, 33 of 33 newly generated trajectories and 31,856 writes reproduced with the recorded joint observations, placements, events and terminal counts. Previously archived trajectories were reissued from observations. None required a new physical branch for reset. No hardware, player, permission, launcher or qualification changes were made.

The four native or replay archives record 1,022.64 CPU seconds. The study ledger counts 1,055.64 including screening (2.11), scoring (3.51), credit (3.02), retention (5.50), chart (0.06), cutoff analysis (2.82) and two test runs (5.03 and 10.95). Counts use native and witness readings before final writes and exclude shutdown, short inspections and hashing. Fourteen tests passed.

## Reproduce

Run from the repository root using the existing table environment and a single available CPU. The first two checks use the supplied archives and source hashes.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1777_rally_reuse/files.sha256
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_reuse.py
```

For a fresh run use a disposable checkout with the six study plans and all earlier inputs present, with the generated outputs absent. Each script refuses to replace its archive. The two physical processes can divide the roster at a different place depending on CPU times. The recorded timing fields affect file hashes. The tests retain the supplied cutoff and complete verification counts.

```sh
taskset -c 2 .venv/bin/python -m scripts.continual.rally_reuse_screen
(ulimit -t 584 && taskset -c 2 .venv/bin/python -m scripts.continual.rally_reuse_native)
(ulimit -t 212 && taskset -c 2 .venv/bin/python -m scripts.continual.rally_reuse_complete)
taskset -c 2 .venv/bin/python -m scripts.continual.rally_reuse_score
taskset -c 2 .venv/bin/python -m scripts.continual.rally_reuse_credit
taskset -c 2 .venv/bin/python -m scripts.continual.rally_reuse_retention
taskset -c 2 .venv/bin/python -S -m scripts.continual.rally_reuse_plot
(ulimit -t 388 && taskset -c 2 .venv/bin/python -m scripts.continual.rally_reuse_replay)
(ulimit -t 180 && taskset -c 2 .venv/bin/python -m scripts.continual.rally_reuse_finish)
```
