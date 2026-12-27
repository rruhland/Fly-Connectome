# CL1852 · Did extra practice after a saved shot make the next games better?

**Keep the current player.** Carrying optical experience earned 65 returns against 63 frozen and 83 restoring the same estimate at every start. Only five of 79 measurements could revise a stroke. A direct save occurred against cold only. Removing the largest gain left Carry behind every control. Early forecasts slightly improved against freezing, with a larger gain available simply using unit strength.

[Protocol](PROTOCOL.md) · [Locked order and priors](lock.json) · [Active records](games.json.gz) · [Scores](results.json) · [Independent replay](witness.json) · [Checksums](files.sha256)

![Paired scores and changes of issued movement by start](games.svg)

## What the player learns

A late correction in [CL1846](../cl1846_return_effect/README.md) extended CL930 game 6 from 13 to 26 legal returns. It also changed the optical feedback available to the ordinary learner. Exchanging the scalar carried into subsequent games let the ordinary motor reproduce six changed games in full.

Here every player uses the same [CL908](../cl908_intercept_memory/README.md) acquired motor and assisted tracking. There is no late correction in these trials. The motor issues a continuous command on each of five joints at 60 Hz. The learned optical response multiplies an estimate of how much the arrival changed over four reads after the cue. The multiplied change can revise the remaining movement only if the cue had at most four consecutive inward packets. The first four writes stay intact. When a later inbound estimate arrives it can teach the regression, including on a lost stroke or a long history for which no revision was allowed. The motor bank used earlier offline demonstrations. Active control has no backpropagation, planning teacher, court state or donor identity.

[Recover the estimate](../../scripts/continual/rally_carry.py) through game 6 on each branch from the public forecasts, read-four evidence and subsequent observations. Starting scalar .940251 after saving the shot and .935566 after losing it. Regression denominator 445.08 vs 422.27. The five protocols share the motor, optics and available updates.

| Condition | At panel entry | Between games | Within play |
|---|---|---|---|
| Carry | Saved | Retain | Update |
| Fixed | Saved | Retain | Freeze |
| Reset | Saved | Restore saved | Update |
| Failed prior | Failed scalar at saved denominator | Retain | Update |
| Cold | Empty | Retain | Update |

Changing only the starting estimate in the failed-prior condition preserves the rate at which new evidence can move it. Unequal experience created the donor estimates. Each role starts afresh on each panel, with no carry between panels. The diagnostic count of new lessons restarts every game. It does not enter the motor.

## Matched active games

[Runner](../../scripts/continual/rally_carry_native.py) · [Independent batch fit and scoring](../../scripts/continual/rally_carry_score.py)

Use the first eight starts on each of two earlier development decks, [CL624](../cl624_fresh_groups/README.md) and [CL651](../cl651_fresh_motion/README.md), alternating in original within-panel order. Both had earlier studies with different players. All launch and continuation IDs are disjoint from the CL908 demonstration IDs and the CL1846 histories. Neither deck is a held-out qualification test. New simulated camera trajectories have a reactive opponent and stock physics. A trajectory is reused only when a role reissues every command from public observations. Otherwise launch the game from its start. Score only legal arm returns. A serve earns zero and an opponent fault preserves the streak. Only arm failure ends a completed game.

For every trajectory, verify the assignment including replacement serves, every receipt and bounded joint command, chronological requests, rewards and ending score. Refit the scalar from earlier measurements at each request. Require identical histories through the observation at the first different command and the same incoming opponent contact and table bounce. Immediate credit is a changed legality on this offer. The following offer can already differ. A paired best-start omission removes a score while leaving each player's learning history intact.

Measured rapid turns are the second reversals within three reads with adjacent changes exceeding .001 rad. Issued reversals use .001 command units. Jerk per RMS speed is in s⁻². Whole games include different later approaches. Local motion compares equal intervals from two reads before the first changed write through up to 20 more reads. Motor execution time and real-arm suitability remain untested.

### Active results

The 610 CPU second launch limit stopped play before CL624 start 7 under the failed prior. **14 complete matched starts out of 16**, seven per panel. Carry, Fixed and Reset on the extra CL624 start scored 12, 5 and 16 respectively. These three are excluded from all matched averages. In all, 73 completed games used 32 distinct physical trajectories. Verified all 47,043 active commands. An initial scoring check caught an assumption of one point per game in a motion helper. Passed each point as a separate interval to that helper, preserving all serves and excluding derivatives across point boundaries.

| Condition | CL624 | CL651 | Total | Median | Best | First three per panel | Touched final fault | Issued jerk / speed | Measured jerk / speed | Measured rapid / s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Carry | 40 | 25 | 65 | 3 | 20 | 17 | 8 | 1894 | 962 | 3.368 |
| Fixed | 38 | 25 | 63 | 3 | 14 | 27 | 7 | 1891 | 954 | 3.331 |
| Reset | 55 | 28 | 83 | 3 | 20 | 33 | 7 | 1920 | 971 | 3.530 |
| Failed prior | 38 | 26 | 64 | 3.5 | 12 | 24 | 6 | 1903 | 967 | 3.474 |
| Cold | 25 | 27 | 52 | 3.5 | 9 | 19 | 8 | 1922 | 970 | 3.391 |

All five histories had zero immediate faults, zero partner misses and zero fallback choices. No rapid issued turns. The first start per panel summed to six returns each for Carry, Fixed and Reset, seven each for Failed prior and Cold. All 79 carrier requests yielded later labels, but revisions occurred in just four games. No improvement in the median. The protocol does not establish a reset advantage either. Its largest advantage over Carry alone accounted for 16 of 18 extra returns, and its measured rapid turn rate was higher.

| Carry vs | Changed games | Net | Omit best | First affected offer gained / lost | Next offer net where both arrived | Local measured jerk / speed, Carry vs other |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 4 | +2 | −10 | 0 / 0 | −1 of 4 | 287.3 vs 286.9 |
| Reset | 3 | −18 | −19 | 0 / 0 | −1 of 3 | 264.2 vs 263.7 |
| Failed prior | 4 | +1 | −7 | 0 / 0 | −2 of 4 | 287.3 vs 287.0 |
| Cold | 4 | +13 | −3 | 1 / 0 | −2 of 3 | 287.3 vs 321.0 |

Local rapid rates all zero. CL624 start 2, follow-up 3, was legal under all five conditions. Changing from Reset to Carry first altered a command by norm .0000097. The next return failed for Carry. Final scores 20 to 4. On start 5, follow-up 4, Carry and Fixed were both legal on that shot and the next, yet finished at 20 and 8. Cold missed that changed shot. A single direct save cannot explain most of the active variation.

### Does more experience help the prediction?

Fit all five variants again to the same public measurements from Carry. Compare the forecast before each update to the later optical estimate, normalizing each error by 30 mm lateral, 30 mm vertical and 10 ms timing, then average over coordinates and finally games. The first five available forecasts per game include 55 observations on 14 starts. The actionable subset has five forecasts on four starts. Unit and zero are paired prediction checks here.

| Forecast | First per start | Early | All | Actionable |
|---|---:|---:|---:|---:|
| Carry | .3800 | .4580 | .4643 | .4592 |
| Fixed | .3801 | .4582 | .4647 | .4652 |
| Reset | .3801 | .4582 | .4646 | .4631 |
| Failed prior | .3801 | .4583 | .4646 | .4632 |
| Cold | .3849 | .4793 | .4767 | .5641 |
| Unit | .3793 | .4545 | .4609 | .4127 |
| Zero | .4003 | .5257 | .5301 | 1.3264 |

The new measurement was useful. Carrying a fitted response missed the 10% forecast target against both controls. This common-history diagnostic holds opportunity fixed, whereas the active forecasts condition on each player's own shots.

## Can the arm actually express the difference?

[Resolution plan](RESOLUTION.md) · [Longer histories](REACH.md) · [Court replay](../../scripts/continual/rally_carry_witness.py) · [States](states.npz) · [Paired evaluator](../../scripts/continual/rally_carry_resolution.py) · [Measurements](resolution.json.gz) · [Summary](resolution.json)

Post hoc diagnostic planned after seeing the early contrast. In an independent native court, verify encoders, contacts, events, placements and awards and save the physical cue states only for evaluation. Reconstruct all proposed movements from public estimates with the first four rates fixed. In a separate practice court reissue each movement twice with the native feedback and tape evaluators. Grade only this return, never a later one. Compare continuous writes with CL416 bounded rounding of the updated targets starting at read four on a 4096-count grid. The latter is a sensitivity check, with no hardware involved. Stable means legal at nominal and ±1 mm of incoming cue height, holding writes fixed. On any nominal differences also check six intermediate heights. Shifts of the same shot are correlated.

The original test covers public cue histories of at most four inward observations. The separate exploratory test removes this restriction on the other follow-ups. Reconstruct the five states from the same carrier stream to isolate effects on identical prefixes. Include the unit multiplier and zero as additional controls. In the longer histories the original movement is zero correction. A longer-history comparison cannot establish an active-learning gain. Compare maximum absolute joint differences across common prefixes through the earlier of 20 reads after revision and the recorded approach, scaled into 4096 counts per revolution. All runs preserve the original cue and available read-four evidence.

The independent court verified every matched Carry trajectory and the other 20-return streak, Reset on CL624 start 2, covering 10,834 physical commands and all 65 eligible cue states. Its 145 CPU second between-game limit left 17 of 32 distinct trajectories with public action and score checks only.

| Common history | Short continuous | Short rounded | Long continuous | Long rounded |
|---|---:|---:|---:|---:|
| Carry | 5 / 5 | 5 / 5 | 46 / 42 | 47 / 42 |
| Fixed | 5 / 5 | 5 / 5 | 46 / 42 | 47 / 42 |
| Reset | 5 / 5 | 5 / 5 | 46 / 42 | 47 / 42 |
| Failed prior | 5 / 5 | 5 / 5 | 46 / 42 | 47 / 42 |
| Cold | 4 / 4 | 4 / 4 | 46 / 41 | 47 / 42 |
| Unit | 5 / 5 | 5 / 5 | 46 / 42 | 47 / 42 |
| Zero | 2 / 2 | 3 / 2 | 46 / 42 | 47 / 42 |

Entries are legal / stable, out of five short or 60 longer histories. The revision itself made a difference on short histories, 2 → 5 nominal and stable, one net gain after omitting the best game. Unit strength matched all five. Relative to Fixed, peak differences before contact had medians .365 count in reference and .397 measured on short histories. Rounding left just two different tapes out of five. On the 60 other follow-ups forcing revision changed every continuous tape against Fixed, yet only three rounded tapes differed. Median peak reference and measured differences were both below .005 count. No nominal gains even over zero correction in either panel. The proposed expansion fails.

**Conclusion.** Test whether earlier access to an informative measurement matters, with matched direct stroke outcomes at practical command resolution. Additional fine adjustments to the learned scalar have little immediate leverage here. No generalization to a real arm, sealed data, or qualification. Standard players, launcher and hardware untouched.

## Reproduction

Use a checkout of table-tennis revision `e9d85c378` with these additions. Check released evidence from the repository root. For regeneration use a separate copy with the new artifact directory containing only the README and the three plans. The runner and scorers refuse existing outputs. Capture a new lock and retain the new timings. CPU stops can change the length of a replication, its witness coverage and file digests.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1852_rally_carry/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_carry.py

# Regeneration only, in the separate copy
taskset -c 3 .venv/bin/python -m scripts.continual.rally_carry_native
taskset -c 3 .venv/bin/python -m scripts.continual.rally_carry_score
taskset -c 3 .venv/bin/python -m scripts.continual.rally_carry_witness 145
taskset -c 3 .venv/bin/python -m scripts.continual.rally_carry_resolution
taskset -c 3 .venv/bin/python -m scripts.continual.rally_carry_figure
```

21 tests passed. Recorded CPU total 922.33 seconds. Active games 612.79, final scoring 9.11, independent court 158.76 and diagnostic 86.48. Additional checks include 10.13 for interim scoring, 10.03 on the motion assertion, 7.75 on the matched proposal preview, 19.60 to fix a duplicate point and tape index key before diagnostic scores, 1.04 for the chart and 6.63 across two test runs. Excludes short inspections, checksums and serialization after internal stamps. Usage unknown.
