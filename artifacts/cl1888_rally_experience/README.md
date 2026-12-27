# CL1888 · What a missed return can teach about a sideways forecast error

**Keep the existing player.** After a 60 mm sideways shift in the assisted forecast, a learner using only its last movements and their legal or failed outcomes recovered 11 returns without displacing any on CL914. It lost two on a second roster with the smaller opposite shift and lost one when forecasts were clean. The learner chose the correct sign just twice in 115 attempts on the second roster. A simpler method that ignored the geometry of individual movements matched or beat both stressed scores.

[Locked protocol](PROTOCOL.md) · [Direct learner](../../scripts/continual/rally_experience.py) · [Native trials](trials.json.gz) · [Results](results.json) · [One-step credit](credit.json) · [Crossed schedules](cross.json) · [Checksums](files.sha256)

![Timeline of the injected shift, the chosen correction and cumulative paired wins](history.png)

## Learning from a single binary outcome

Start from the [CL908](../cl908_intercept_memory/README.md) motor learned from earlier offline demonstrations. Each camera forecast retrieves joint travel, terminal rates and timing for one five-joint movement. Use the initial assisted forecast only, omit later optical revisions in every experimental movement and apply bounded CL416 rounding at 4,096 counts per revolution. The experiment uses the existing timing of the cue. No rollout, search, backpropagation, launch identifier or simulated state enters the movement or the learning rule.

Practice on 159 earlier CL909 follow-ups. For each, issue five movements with deliberate offsets of −100, −50, 0, 50 and 100 mm in the lateral input. These earned 24, 114, 124, 103 and 14 legal outcomes respectively. For each movement, estimate the distance from the forecast ball to the center of the proposed paddle in the plane of its face. This uses the integrated joint target and anticipated time, prior optical body calibration and the starting reference. It can differ from the delivered movement. Fit a smooth curve giving the probability of a legal reply at each estimated distance. The 795 paired practice results use extra offline simulation.

Carry three probabilities for possible sideways errors of 0, −50 and +50 mm, initially .60, .20 and .20. Subtract the most likely error from the observed cue and retrieve one movement. For that same movement, compute the predicted distances under all three interpretations of the observed cue. Once the award arrives, multiply each probability by the chance of the observed result at its associated distance. Normalize and mix back 5% of the initial probabilities. Only the chosen movement's nominal legal or failed outcome is used. Contact, exit direction, counterfactual outcomes, other heights and actual bias are excluded. The exposed correction is the entire choice of learned movement. There is no new hand-authored joint offset.

## Historical returns on matched incoming shots

Start each panel with a new belief and keep it across all 24 games. At the forecast interface inject +60, −60, +60 mm for successive groups of eight CL914 games and −40, +40, −40 mm for CL1102. No switch notification. Both sizes differ from the practiced spacings. Also test the clean cues from each roster in a separate stream. The simulator checks each possible movement at the exact historical incoming state and independently reissues the commands. Verify the original continuous action prefix with recorded revision, contact and award separately. The original revised player and the rounded experimental baseline differ.

| Condition | CL914 shifted legal / stable | CL1102 shifted legal / stable | CL914 clean legal | CL1102 clean legal |
|---|---:|---:|---:|---:|
| Carry | 77 / 69 | 74 / 66 | 86 | 89 |
| Frozen at zero | 66 / 50 | 76 / 67 | 87 | 89 |
| Reset every game | 67 / 59 | 76 / 67 | 87 | 89 |
| Most recent receipt | 64 / 50 | 75 / 67 | 87 | 89 |
| Reverse sign assignment | 30 / 18 | 76 / 67 | 87 | 89 |
| Wins only | 66 / 50 | 76 / 67 | 87 | 89 |
| Faults only | 77 / 72 | 77 / 66 | 76 | 82 |
| Hand-set geometric probability | 76 / 72 | 75 / 66 | 86 | 88 |
| Nearest sign supplied to evaluator | 85 / 82 | 87 / 77 | 87 | 89 |

Stable means the same movement won at nominal and both ±1 mm starting heights, with the learning history unchanged. These are correlated perturbations. CL914 had 113 follow-ups. The learner gained 11 and lost zero vs frozen, with net +8 omitting the best game's contribution. Against reset it gained 11 and lost one, again +8 after omission. Contacts 94 vs 90 frozen. On 115 CL1102 returns it gained zero and lost two against both comparators, with 97 vs 98 frozen contacts. Clean CL914 lost a first follow-up after a spurious correction. Fault-only learning incurred 11 and seven net clean losses.

The first follow-up of each game gave 14 vs 13 wins on shifted CL914 and 16 vs 17 on shifted CL1102. Over the first five per game, 78 available on each panel, scores were 52 vs 44 then 45 vs 47. Shifted CL914 block scores were 18, 15 and 44 vs 17, 13 and 36. The learner first chose the correct sign on attempts 22, 12 and nine of those blocks. Carry and frozen both won three, two and two of the first five offers in each block. Shifted CL1102 gave seven, 36 and 31 vs nine, 36 and 31. The only correct signs came in the middle block, first on attempt 38. The restoration gains on CL914 came late. The learner stores a belief about the present alignment, with no separate recall of a previous setup.

For shifted CL914, measured rapid turns fell from 40 to 31 and jerk per speed fell from 513.4 to 509.6 per second squared at RMS speed 1.338 to 1.350 rad/s. On CL1102 rapid turns rose from 65 to 66 and jerk per speed fell from 534.9 to 533.7 at 1.364 to 1.363 rad/s. Issued rapid turns stayed zero. Measure the five axes at 60 Hz through the shortest common observed prefix, capped at 46 samples, excluding recovery. A rapid turn repeats a reversal within three reads with both steps above .001 in magnitude. Full per-joint and issued metrics are in the results.

## Which feedback mattered?

[Credit plan](CREDIT.md) · [Analysis](../../scripts/continual/rally_experience_credit.py)

Withhold only the most recent receipt while retaining all earlier beliefs, the same movement, and identical forgetting. Rejoin the original sequence after testing the next offer. On shifted CL914 the receipt changed eight next choices, gaining four and losing one. Three gains came after faults and one after a win. Within games it gained three with no losses, across games one with one loss. On CL1102 it changed four choices with no score differences. These isolated comparisons cannot be added to the ongoing learning advantage.

Win-stay, cycle after a loss gave 68 or 69 on shifted CL914 and 74 or 70 on shifted CL1102 depending on direction. Always compensating for the same sign gave 24 or 71 and 51 or 51. Replacing the estimated distances with a table of the five practiced success rates, indexed only by the hypothesized uncompensated displacement, earned 77 and 77. This control requires no body prediction. The primary results give no reason to prefer the learned distance curve.

## Crossing the two error sizes and directions

[Follow-up plan](CROSS.md) · [Nominal reissues](cross.json.gz) · [Analysis](cross.json)

The first two comparisons changed the roster, sign and magnitude together. After seeing those results, cross the two sizes and both starting signs on each roster. Every schedule reverses after eight games and restores after sixteen. Start the learner anew for each schedule. Reissue all original shifted movements exactly, including measured paths and nominal grades. The added schedules share physical opportunities and have only nominal checks.

| Panel | First shift (mm) | Frozen | Reset | Carry | Gained / displaced vs frozen | Correct sign | Geometry | Sign supplied |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CL914 | −60 | 64 | 68 | 81 | 19 / 2 | 100 | 82 | 86 |
| CL914 | +60 | 66 | 67 | 77 | 11 / 0 | 72 | 76 | 85 |
| CL1102 | −60 | 61 | 66 | 76 | 19 / 4 | 80 | 79 | 89 |
| CL1102 | +60 | 72 | 72 | 81 | 11 / 2 | 83 | 81 | 87 |
| CL914 | −40 | 85 | 85 | 82 | 0 / 3 | 34 | 82 | 85 |
| CL914 | +40 | 79 | 80 | 80 | 1 / 0 | 15 | 83 | 86 |
| CL1102 | −40 | 76 | 76 | 74 | 0 / 2 | 2 | 75 | 87 |
| CL1102 | +40 | 83 | 83 | 83 | 0 / 0 | 0 | 83 | 89 |

On all four larger shifts, Carry earned 9–17 more than frozen and 9–13 more than reset. Every gain remained positive omitting the best game's contribution. On all four smaller shifts it earned at most one more than frozen and never beat reset. The observation supports a narrow benefit of accumulating binary outcomes in severe persistent misalignment. Three of the four larger shifts did equally well or better with hand-set probabilities.

[Diagnostic plan](EVIDENCE.md) · [Frozen-action likelihoods](evidence.json)

On the frozen sequence, compare the log probability assigned to the actual award under the nearest signed alignment and under no misalignment. The signed hypothesis is changed at the true scheduled boundaries **for diagnosis only**. Summed over offers, the signed hypothesis led zero by 9.16–17.84 natural log units on every 60 mm schedule and trailed zero by 1.86–10.87 on every 40 mm schedule. Even at 40 mm it always beat the opposite sign. With clean cues, zero beat either sign over each panel. These are contrasts under a fitted model of correlated outcomes. The weak-error problem is present even before feedback alters the actions. Next test whether an independent visual observation of the arm in the camera frame can distinguish a moderate offset from correct registration early enough to preserve clean wins.

## Limits and reproduction

These experiments measure direct behavior on isolated incoming states. They cannot estimate streak length. A changed stroke in a game could alter the next ball or end the game. The credit histories here always proceed to the next archived opportunity. The injected translation affects the assisted cue after tracking. A physical camera change could alter the cue timing, velocity estimates and detection itself. No new launches, sealed evaluation, real camera test, hardware operation, standard player or safety changes.

Use table-tennis revision `6ac9bcf93` plus these files. Run checks at the repository root. For regeneration use a disposable copy retaining the four plans and README only in the new artifact directory. Internal timings change file hashes. For the crossed study first verify all fields except CPU in the regenerated primary trials against the released archive, then retain that released primary archive for its exact source pin. Alternatively refresh the single FIRST pin in the disposable crossed runner after that comparison.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1888_rally_experience/files.sha256
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_experience.py

# Regeneration in the separate copy
taskset -c 2 .venv/bin/python -m scripts.continual.rally_experience_native
# Compare and retain the pinned trial file as described above before continuing.
for stage in score credit plot cross cross_score evidence
do
  taskset -c 2 .venv/bin/python -m "scripts.continual.rally_experience_${stage}"
done
```

21 tests passed. The primary run checked 5,286 tape and height combinations, including continuous historical controls. The crossed study checked 2,736 nominal movements including the original shifted movements. CPU total 370.13 seconds from shell user plus system timings including subprocesses. Primary native execution 248.17, primary scoring 8.34, credit 1.32, figure 1.63, crossed execution 103.67, crossed scoring 1.33, likelihood diagnostic .98 and four test runs totaling 4.69. Excludes brief inspections and checksums. Usage unknown.
