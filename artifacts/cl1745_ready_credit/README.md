# CL1745 · What does table experience add after Ready?

**A table-trained response estimate helped with one first-attempt pair across every timing shift.** With [CL1704](../cl1704_ready_from_table/README.md)'s preparation rule, erasing table training from the observer reduced total powers on 20 initial offers from 25 to 23. It also reduced powers on 120 independent restarts from 152 to 140. The trained model preserved every opening in that comparison and lost one repeat. The newest roster tied on every release. Keep the existing player.

The gain depends on how the estimate is used. Our primary method carried the reduced uncertainty from Ready into play and lost an opening against its cold control. The stronger comparison above comes from a **follow-up on the same development cases**, with a different treatment of uncertainty. Both use a motor with substantial bounce practice. The evidence concerns how to move a particular arm. It cannot establish acquisition of bouncing from table experience alone.

[Primary protocol](PROTOCOL.md) · [Code](../../scripts/continual/ready_credit.py) · [Results](results.json.gz) · [Follow-up plan](EXTENSION.md) · [Ablations](../../scripts/continual/ready_credit_parts.py) · [All 16 combinations](parts.json.gz) · [Tests](../../tests/test_ready_credit.py) · [Hashes](files.sha256)

## What was available

Use the initial offers from four setups each on CL1680, CL1684, CL1693, CL1726 and CL1737. Repeat the same initialization on all six recorded releases per setup, including the first. Each restart gets its own 60 original public preparation readings and preceding commands, followed by its own rounded pitch feedback during play. The 100 later releases inherit the original player's prepared poses and images, including exposure to unannounced actuator changes in the later rosters. They give additional action tests. They are not first offers on new setups. No history flows from one restart to another. A separate chronological replay verified every original pitch command, rounded encoder receipt and physical contact.

The three observer starts come from [CL952](../cl952_body_recheck/README.md). The broad and narrow models saw equal table movement exposure, 4,187 intervals, with varied versus single response dynamics. Cold uses a generic impulse with covariance four times the identity. The cold **observer** receives no table training. The common direct rate law stays fixed in every comparison.

Before updating in play, predict the first five available pitch increments on identical recorded commands. Average absolute count errors over joints and intervals within a release then over starts. All 20 first offers and 116 of 120 releases started. One first offer, 173710, gave four intervals before expiry. Four unstarted releases count zero in every power score. The designated held-ball attempts are outside the comparison.

## Primary comparison

For Ready, condition the full mean and covariance on pitch displacement from rest. Keep cross-joint correlations. The extra table experience rows also receive the half-size [CL1740](../cl1740_stroke_order/README.md) forward requests on the current synthetic actuator or the next group's actuator, with targets identical between the two. Only simulated encoders and commands reach the estimator. This costs additional exposure on the specific body. Generic uses the exact CL1704 estimator instead. Frozen disables learning during play.

Early error is on first offers. All includes the first offers. Count consecutive powered lifts from the second contact, upward speed above 50 mm/s and rise at least 45 mm before expiry. High uses 50 mm. Minima sum the lowest count per release over 13 free-flight timing offsets from −10 to +10 ms with the actual commands fixed. Turns count rapid measured and issued pitch reversals.

| Start | First interval / five | First powers | All | High | Minima 45 / 50 | Reach 1 / 2 / 3 | Turns |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cold | .100 / 1.643 | 23 | 141 | 134 | 128 / 120 | 99 / 39 / 3 | 74 / 79 |
| Narrow | .253 / 1.513 | 22 | 136 | 129 | 125 / 116 | 97 / 37 / 2 | 69 / 72 |
| Broad | .266 / 1.520 | 23 | 142 | 134 | 128 / 121 | 99 / 39 / 4 | 70 / 76 |
| Cold + Ready | .601 / 1.106 | 23 | 145 | 139 | 133 / 128 | 102 / 39 / 4 | 74 / 76 |
| Narrow + Ready | .246 / 1.238 | 21 | 142 | 137 | 128 / 122 | 98 / 39 / 5 | 71 / 65 |
| Broad + Ready | .249 / 1.030 | 25 | 150 | 136 | 133 / 128 | 108 / 38 / 4 | 73 / 65 |
| Broad mean only + Ready | .523 / .960 | 23 | 144 | 137 | 135 / 130 | 102 / 39 / 3 | 69 / 68 |
| Broad covariance only + Ready | .272 / 1.073 | 23 | 149 | 137 | 134 / 129 | 107 / 39 / 3 | 72 / 66 |
| CL1704 generic | .194 / .821 | 25 | 152 | 137 | 134 / 129 | 109 / 39 / 4 | 65 / 68 |
| Broad + same arm | .265 / .937 | 25 | 148 | 137 | 131 / 124 | 105 / 40 / 3 | 64 / 64 |
| Broad + same arm + Ready | .253 / .845 | 25 | 149 | 135 | 133 / 129 | 108 / 38 / 3 | 63 / 65 |
| Broad + other arm + Ready | .259 / 1.215 | 23 | 145 | 136 | 129 / 122 | 105 / 37 / 3 | 70 / 66 |
| Cold + Ready frozen | .601 / 1.106 | 23 | 145 | 139 | 135 / 129 | 102 / 38 / 5 | 67 / 67 |
| Broad + Ready frozen | .249 / 1.030 | 25 | 148 | 135 | 130 / 126 | 107 / 37 / 4 | 76 / 64 |

* **Ready itself** reduced broad five-read error by 32.3% and cold by 32.7%. Cold worsened on the first interval. Broad + Ready versus cold + Ready gave only 6.9% less early error and 7.2% more over the last two rosters pooled. It beat narrow + Ready by 16.8%. The primary 10% prediction criterion against both fails.
* **Play with the full posterior** gained two initial powers against cold + Ready, preserved after any one setup omission. The full panel gained nine and lost four, displacing one opening and losing three overall at 50 mm. Freezing broad + Ready changed 18 first command histories with no first score change. Updating gained two later powers without nominal losses against frozen. One of the gains was an opening. Issued turns rose by one. The first advantage over cold survives without learning during the drop.
* **Extra practice on this arm** cut first five-read error another 17.9% relative to broad + Ready and 30.5% relative to the wrong body. The smallest reductions under any setup omission were 16.7% and 27.5%, with 14.9% and 33.7% on the later two rosters. This passes the prediction screen. It changed 17 first movements against ordinary broad + Ready, gained zero powers and lost one later triple on 169332. The generic estimator with ordinary Ready had lower error even without those extra movements.

## Which parts of the table-trained estimate matter?

Following the primary comparison, use the CL1704 rule for all 16 combinations of four trained or generic ingredients. This rule conditions the mean one joint at a time, then restores the starting active covariance. The four columns in the archive key indicate trained response mean, per-joint covariance shape during Ready, coefficient variance scale during Ready, and active covariance. The scale learned in CL1704 comes from 256 simulated bodies. The other trained ingredients come from CL952 broad. Cold replaces each with its CL952 generic counterpart. This fully cold comparison retains the original covariance in play, explaining the different 140 versus 145 cold totals between methods. All 120 fully trained histories match CL1704 generic in the primary replay.

| Learned ingredients | Key | First five error | First | All | High | Minima 45 / 50 | Turns |
|---|---|---:|---:|---:|---:|---:|---:|
| All | 1111 | .821 | 25 | 152 | 137 | 134 / 129 | 65 / 68 |
| All except mean | 0111 | .940 | 23 | 145 | 136 | 132 / 129 | 68 / 70 |
| All except shape | 1011 | 1.037 | 23 | 144 | 133 | 133 / 125 | 71 / 69 |
| All except scale | 1101 | .811 | 26 | 153 | 139 | 135 / 129 | 66 / 68 |
| All except active covariance | 1110 | .821 | 24 | 150 | 137 | 136 / 130 | 68 / 69 |
| Scale only | 0010 | 1.198 | 23 | 143 | 137 | 128 / 122 | 75 / 76 |
| None | 0000 | 1.106 | 23 | 140 | 134 | 129 / 123 | 73 / 76 |

At the original settings, replacing the trained mean or shape separately erased both nominal first gains. Five-read error rose from .821 to .940 or 1.037. The full combination reduced error by 12.7% and 20.9% against these deletions. Both reductions stayed positive after every omission and on the last two rosters pooled. The learned variance scale alone was insufficient. Removing that scale improved the score, including an opening on 169310. The ingredients interact. For instance, using only the shape and active covariance (0101) also gave 26 first powers. Neither the single removals nor the best cells show a unique necessary solution.

Against 0000, the full combination passed the nominal screen. Five-read error fell 25.8%. The minimum advantages after omitting any one setup were 23.2% in error, one first power and nine powers overall. The first commands agreed on every initial offer. Both gains changed the **third** active write.

* On 167810 the full model earned an opening on seven offsets, including nominal, versus three for cold. Neither reached 50 mm. Both minima were zero.
* On 172610 the full model earned a pair on all 13 offsets versus one for cold, also at 50 mm. Freezing the broad posterior in the primary replay kept this pair. This is one robust case under command-preserving time shifts.

Across all restarts, trained versus fully cold totals by roster were 32 / 28, 30 / 28, 29 / 26, 34 / 31 and 27 / 27. The trained estimate gained 13 powers, lost a repeat on 172602 and displaced no nominal opening. At 50 mm it lost powers on 168429 and 172602. Timing minima fell on 168424 and 169329. Median one for both. Neither reached four or eight. Peak travel after expiry rose from 2.973° to 2.999° over up to 15 available pitch intervals. There were 104 full windows, nine shorter windows and seven without a measurable tail.

## Retention and limits

Use first-five held-out CL641 table increment error before and after each independent bounce. Broad + Ready improved from .264 to .226 counts with one regression across 120. Extra same-arm experience plus Ready improved .236 to .220 with 14 regressions. CL1704 generic improved .229 to .205 with 26 regressions, including five first offers. This meets the mean prediction retention rule. Active table returns remain untested.

These are archived simulated releases with earlier preparations, fixed camera and permission histories, simulated actuator responses, and a previously learned bounce law. No extra table movement is necessary in the stronger matched comparison. No finding establishes hardware success or the ability to move safely after a stop. The first-offer evidence rests on two examples, one timing-sensitive. Test independently with new images and launches, including dual-mode responses like CL1737, and require protected repeats and stopping travel.

## Reproduction

Use a separate checkout with both new compressed outputs absent and the two plans retained. The tests can run directly on the published archive. Use the repository Python environment with C++, OpenCV and EGL. Run from repository root.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 1 .venv/bin/python -m scripts.continual.ready_credit
taskset -c 1 .venv/bin/python -m scripts.continual.ready_credit_parts
taskset -c 1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_ready_credit.py
sha256sum -c artifacts/cl1745_ready_credit/files.sha256
```

The primary and follow-up archives contain 67 and 70 input hashes. Six tests cover independent sequential updates, held commands, opening predictions, matched prior reissues, both archives and timing. Generation took 9.86 and 11.90 CPU seconds, tests 2.29. Total with input checks, a failed receipt shape assertion, validation replay and summaries approximately 39.82 CPU seconds. The original trace already stores only the three pitch encoders. Preparation uses all five encoders and selects those three.
