# CL1802 · Does learning when joints enter the strike make more returns possible?

**Keep the existing motor.** On 228 historical follow-ups the primary offline teacher earned 184 legal returns against 183 for the learned early preparation. The extra return on 11580 also worked when the model assumed perfect tracking. A separate direct correction lost five wins. The new crossing diagnostic chose exactly the same 25 interventions as a check on the original intended pose. There is no evidence of improved complete games, useful retained updates or readiness for deployment.

[Teacher plan](PROTOCOL.md) · [Direct follow-up](DIRECT.md) · [Crossing test](CROSSING.md) · [Height test](GRID.md) · [Source and output hashes](files.sha256) · [Tests](../../tests/test_table_horizon.py)

## What the comparison can tell us

Use every [CL1609](../cl1609_split_pace/README.md) follow-up from CL914 and CL1102, 113 and 115 on two sets of 24 historical starts. Each forecast comes from the original assisted camera. Begin at the same first inward reading after a previous arm award. Reissue the frozen CL909 five-joint early motion up to the ordinary cue. All new actions use that common preparation. An original CL919 estimate of tangential gap above 55 mm flagged 71 approaches including all 28 original complete misses. Keep the other 157 early actions with their pinned grades. Nominal means the original physical state. Three-height wins require the same commands at nominal and ±1 mm incoming ball height, applied at the first inward reading.

Every new movement uses the public forecast, encoders and references. Simulation state stays in the evaluator. Each new branch is independently verified by a second native command replay. The online estimate receives readings from only its own selected nominal movement before the next example. At most 72 readings per offer, compared with at least 84 between successive archived follow-ups. Incoming images, opponent actions, earlier state at the next cut and any optical revision on an unchanged strike stay historical. A different stroke in a real rally would change these. One learned correction here does not establish adaptation in closed-loop play. The roster is already development data. No new starts, restricted seeds, hardware, launchers, changes to limits or changes to the player.

## The acquisition and the test

[CL1791](../cl1791_transit/README.md) showed that faster nominal travel did not buy the desired impact pose. Model the encoder error on each joint from its eight most recent reference increments. Fit by regularized least squares to 3,917 valid windows of ordinary CL909 movement, then add observations only after an approach. CL909 has no launch overlap with CL914 or CL1102. The position estimate improved against the ideal target on 67 of 68 evaluable standard-speed CL1791 proposals, the velocity estimate on 28. At the faster speed it improved positions on 45 and velocities on 14 of 67. The numbers below are median norms across five axes. The bracketing observations can include the effect of a collision.

| Prior movements | Valid / all | Position error before → after, rad | Velocity error before → after, rad/s |
|---|---:|---:|---:|
| CL914 standard | 31 / 33 | .059 → .022 | .729 → .761 |
| CL1102 standard | 37 / 38 | .070 → .035 | .769 → .775 |
| CL914 faster | 31 / 33 | .236 → .198 | 2.933 → 3.168 |
| CL1102 faster | 36 / 38 | .167 → .150 | 1.965 → 2.070 |

The [offline teacher](../../scripts/continual/table_horizon.py) fits the meeting time and two joint rates per axis from the early motor's moving reference. Each joint can begin its transition into driving speed at a different time. The midpoint can move ±1.75 reads from four reads before impact. Use the learned optical arm, measured practice speed quantiles, 32 initial guesses, 24 rounds of numerical probes and one lowest-cost movement. No backpropagation or gradients through the simulator. Median teacher CPU was 74.4 ms per updating proposal. Keep this outside online play.

Only substitute if the ordinary projected gap exceeds the 76 mm face radius and the teacher predicts a gap at most 55 mm, exit error at most .60 m/s and table penetration at most 2 mm. The model changes its choice only twice in 71 warnings. The column at right shows all proposals as a separate diagnostic. The memory never uses unselected outcomes. Each pair in the table is nominal / three-height wins.

| Role | Substitutions | CL914 | CL1102 | Total | All proposals on 71 |
|---|---:|---:|---:|---:|---:|
| Original wait | 0 | 89 / 84 | 91 / 82 | 180 / 166 | 27 / 20 |
| Early | 0 | 92 / 85 | 91 / 83 | 183 / 168 | 29 / 22 |
| Lag updated, separate timing | 2 | 92 / 85 | 92 / 84 | 184 / 169 | 33 / 26 |
| Lag frozen, separate timing | 1 | 92 / 85 | 91 / 83 | 183 / 168 | 32 / 25 |
| Lag frozen, common timing | 1 | 92 / 85 | 91 / 83 | 183 / 168 | 33 / 26 |
| Tracking assumed ideal | 2 | 92 / 85 | 92 / 84 | 184 / 169 | 33 / 25 |

All six rows earned nine of the first 15 opportunities on each panel. Both gated gains over early came from the same ball, 11580 leg five. Both succeeded at all 41 heights. No primary gain elsewhere. On the 71 common windows the updating teacher and early motor both made 27 rapid measured turns, with absolute RMS jerk 459 vs 459 rad/s³ and RMS speed 1.099 vs 1.096 rad/s. The common-timing teacher, applied everywhere on the warnings, earned four nominal saves and displaced zero wins, all on previously contacted balls. The new timing hypothesis failed. [Native evaluation](../../scripts/continual/table_horizon_native.py) · [Scoring and causal reissue](../../scripts/continual/table_horizon_score.py) · [Trials](trials.json.gz) · [Results](results.json)

## Can a direct correction recover blocked travel?

The registered teacher did not qualify for imitation. In the [separate direct test](../../scripts/continual/table_horizon_direct.py), use the existing motor and a single local linear approximation of the optical arm's response at that movement. Keep the learned position correction and the nominal drive speed. When a rate coefficient would exceed its bound, fix that coordinate and allocate remaining effort among the others in the same linear model. No repeated forecast, nonlinear search or inspection of teacher choices. All 71 warnings use the correction. The final row is the older [CL1732](../cl1732_moving_pairs/README.md) linear correction tested here with fixed preparation. CL1732 originally updated the preparation as well.

| Correction | CL914 / CL1102 nominal | Total nominal / stable | Saved / lost vs early | Rapid measured turns | RMS speed, rad/s | Jerk, rad/s³ |
|---|---:|---:|---:|---:|---:|---:|
| Early alone | 92 / 91 | 183 / 168 | 0 / 0 | 26 | 1.111 | 452 |
| Carried response | 89 / 89 | 178 / 165 | 0 / 5 | 27 | 1.254 | 508 |
| Clip only | 89 / 88 | 177 / 166 | 1 / 7 | 24 | 1.259 | 494 |
| Frozen | 89 / 90 | 179 / 166 | 1 / 5 | 28 | 1.254 | 508 |
| Reset per game | 89 / 90 | 179 / 166 | 1 / 5 | 29 | 1.254 | 508 |
| No lag | 89 / 89 | 178 / 165 | 0 / 5 | 33 | 1.252 | 515 |
| CL1732 formula | 85 / 89 | 174 / 159 | 4 / 13 | 27 | 1.275 | 517 |

Carrying the position model changed all 71 movements against frozen and 69 against reset. Both controls kept a save on 6541 lost by updating. The primary earned eight then nine on the first six starts per panel. A bound was active on 62 proposals. Median execution time from cue input through direct decision was 1.84 ms, maximum 6.97 ms, excluding sensing, initial preparation and actuation. The primary touched five additional balls and lost three prior contacts. None of those five became legal. No role made rapid command turns. Common windows end at the shortest nominal trajectory across compared movements. This length varies among experiments. Rapid means another reversal within three reads on the same axis with both adjacent magnitudes above .001. Speeds differ across roles.

[Native interventions](../../scripts/continual/table_horizon_direct_native.py) · [Public replay and scoring](../../scripts/continual/table_horizon_direct_score.py) · [Recorded movements](direct.json.gz) · [Results](direct-results.json)

## Can we identify which earlier wins to protect?

Three of the older formula's four rescues were untouched balls. [Project the planned early movement](../../scripts/continual/table_horizon_crossing.py) at the cue, including command bounds and the learned lag, before any possible four-read optical revision. Use the older correction only if the predicted crossing distance exceeds the sum of ball and face radii, 96 mm. This is a diagnostic projection with its own [record](crossing.json). It cannot correct an error in the incoming forecast.

The crossing was readable on 70 of 71 warnings. The rule chose 25 changes, including 20 complete misses and one prior nominal win. It rescued 11580 and displaced the award on 10309 leg four. Total 183, three-height wins 169, rapid measured reversals 31 vs 26 for early. The first six starts in each panel stayed at nine legal returns. Frozen, reset, no lag and directly thresholding the original estimated gap made identical decisions. Rotating the lag by two axes lost the sole rescue. Reject the learned crossing rule.

## A denser test changed which movements looked reliable

The [height replay](../../scripts/continual/table_horizon_grid.py) reconstructed full intended commands beyond nominal termination and matched every available command, award at the original three heights and independent tape verdict. Test 71 warnings × 41 heights from −1 to +1 mm every 50 μm × three movements, 8,733 native reissues. The crossing choice selects between two of those movements. The other 157 arrivals are excluded here. The same movements repeat over highly correlated heights.

| Movement across all 71 | Nominal | All three | All 41 | Awards / 2,911 |
|---|---:|---:|---:|---:|
| Early | 29 | 22 | 20 | 1,319 |
| CL1732 formula | 20 | 13 | 11 | 805 |
| Crossing choice | 29 | 23 | 20 | 1,292 |
| Synchronized teacher, ungated | 33 | 26 | 21 | 1,480 |
| Hindsight among early and CL1732 | 33 | 25 | 22 | 1,415 |
| Hindsight also allowing synchronized teacher | 36 | 28 | 22 | 1,556 |

Hindsight uses one fixed movement per arrival for each metric. The synchronized teacher raised individual-height awards from 610 to 676 on CL914 and 709 to 804 on CL1102. **None of its four nominal saves survived all 41 heights.** They earned 25, 34, 29 and 36 on 10451, 3507, 6541 and 9579. Its single new 41-height win, 10835 leg two, had already passed the three-height check on early motion despite winning only 25 samples. The 11580 rescue made by the crossing rule with CL1732 survived 36 heights, compared with 41 for the gated updating and ideal teachers. The actual all-height rescue of an untouched ball by CL1732 was 4708 leg five. Early earned 27 heights and missed at nominal. The crossing rule retained early.

![Legal returns across the 41 heights per approach](heights.svg)

[Grid observations](grid.json) · [Summary](grid-results.json) · [Analysis and figure](../../scripts/continual/table_horizon_grid_score.py)

Fifteen approaches earned zero in all 123 interventions each. Their row indices are in the [summary](grid-results.json) under `full.ceilings.plus_teacher.zero`. These finite examples do not establish physical impossibility. Before asking a selector to learn from more history, test whether a different contact direction or preparation makes any of those 15 playable while protecting the original wins. A reliable selector cannot extract an award where the available actions share the same failure.

## Reproduction

Use repository revision b0404e56d with these additions and the pinned earlier artifacts. Inputs and scripts are hashed recursively in the two compressed trial files and the analyses. The calculators keep simulator setup local to the native entry points. Run the checks from the repository root.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1802_table_horizon/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_table_horizon.py
```

For regeneration in a disposable copy retain all four plans with generated files absent. Elapsed times and consequent hashes change on regeneration. The crossing script pins the original direct movement archive. Use that archived input for exact crossing reproduction. To regenerate from a fresh direct run update its expected digest only after verifying its nominal commands, observations and grades.

```sh
taskset -c 3 .venv/bin/python -m scripts.continual.table_horizon_native
taskset -c 3 .venv/bin/python -m scripts.continual.table_horizon_score
taskset -c 3 .venv/bin/python -m scripts.continual.table_horizon_direct_native
taskset -c 3 .venv/bin/python -m scripts.continual.table_horizon_direct_score
taskset -c 3 .venv/bin/python -m scripts.continual.table_horizon_crossing
taskset -c 3 .venv/bin/python -m scripts.continual.table_horizon_grid
taskset -c 3 .venv/bin/python -m scripts.continual.table_horizon_grid_score
```

## Cost and checks

14 tests passed. Recorded CPU seconds were 82.45 for teacher trials, 2.33 scoring, 72.82 direct, 6.86 verification and scoring, 9.01 crossing, 298.11 height reissues, .19 grid analysis and 4.49 final tests. Total 475.71 using unrounded times on core 3. These measurements omit exploratory inspection, output compression after each internal timestamp, a partial test run and an initial grid reader failure before any evaluation. The first grid invocation tried to read plain JSON as gzip. Corrected the input reader and reconstructed the full intended commands before the successful run. Usage accounting unavailable.
