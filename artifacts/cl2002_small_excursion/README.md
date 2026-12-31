# CL2002 · Learning about the arm before the first drop

**An 800 ms calibration improved first attempts in simulation.** On 140 independent fitted-response offers it gave 175 powered returns vs 158 with [CL1992](../cl1992_edge_return/README.md) from rest. Moving exactly the same way but withholding the measurements from an equally practiced motor gave 163. The weak fitted offers went from 17 to 21 openings in 40 drops, still without a pair. Most of the total gain across all 200 drops came from other arms. The new motor also reversed more often than CL1992.

[Protocol](PROTOCOL.md) · [Practice](PRACTICE.md) · [Comparison](COMPARE.md) · [Roster](roster.json.gz) · [First drops](first.json.gz) · [Paired results and motion](report.json.gz)

These unsealed simulations use a bouncing-specific motor. Each receives one release with no earlier drop or table-play memory. A fixed, disclosed calibration motion before the release is an extra cost. It cannot establish safe clearance, stillness or an unsupported ball. No device, launcher, motor settings, standard controller or protected tests were used.

## What the first drop measured

Keep all waits. Count consecutive powered returns starting at impact two, requiring upward local blade speed above 50 mm/s and at least 45 mm of actual rise before the next contact or expiry. The last column repeats with 50 mm. All rows below cover the same 140 fitted settings, including seven arm and contact families based on earlier Desk fits. A fitted model can still be wrong for a real device.

| First-offer motor | Openings | Pairs | Triples | Fours | Returns | 50 mm |
|---|---:|---:|---:|---:|---:|---:|
| Calibrated | 105 | 43 | 20 | 5 | 175 | 163 |
| Another setup's calibration | 100 | 43 | 18 | 4 | 166 | 148 |
| Mean forecast held fixed | 102 | 39 | 17 | 5 | 163 | 153 |
| Same motion, unconditional fit | 102 | 36 | 16 | 6 | 163 | 153 |
| Same motion, original CL1992 | 99 | 37 | 17 | 6 | 161 | 155 |
| Same motion, learn from play instead | 103 | 36 | 17 | 8 | 168 | 158 |
| CL1992 from rest | 99 | 38 | 15 | 6 | 158 | 148 |
| CL1992 with only positive lag changed | 99 | 37 | 17 | 6 | 161 | 155 |
| Unconditional from rest | 99 | 39 | 16 | 6 | 164 | 154 |
| Learn from play, from rest | 99 | 37 | 15 | 7 | 161 | 152 |
| Import twin calibration, from rest | 105 | 39 | 17 | 5 | 167 | 156 |

Against CL1992, the calibrated motor gained six openings and lost none. Six pairs gained and one lost, six triples gained and one lost, three fours gained and four lost. Against the matched unconditional fit with movement, four openings gained and one lost, seven pairs gained and none lost, five triples gained and one lost. All three prespecified screens passed, including positive net returns after removing the best single change, weak openings and preservation of overall fitted triples. Longer runs remain difficult.

For total returns the descriptive paired 95% bootstrap intervals were +5 to +29 vs CL1992 and +1 to +24 vs the unconditional fit with movement. Removing the largest gain left +14 and +9. Against the alternative that made the same movement and updated from the first six active intervals, the difference was +7 with interval −5 to +20. The latter achieved more fours. The same-drop alternative starting from rest lost three fitted returns vs keeping its initial unconditional rates. These are 10,000 resamples of matched offers, with no correction for multiple comparisons or repeated underlying response laws.

On the 60 other arms the calibrated motor made 139 returns and 28 triples vs CL1992 at 97 and 14. Across all 200 the totals were 314 / 48 vs 255 / 29. There were 196 activations with both methods, median one, longest six, no eights. Of the gain of 59 returns, 42 came from these 60 historical, mixed and faster settings.

## The effect of moving before play

In CL1953 the first negative change to a reference permanently changes which coefficients drive later positive changes. The calibration decreases the shoulder and later the elbow. Changing only those positive responses, without carrying over any physical movement, produced 161 fitted returns with CL1992. Simulating the actual excursion on the same baseline also gave 161 vs 158 without either change. Across 200 offers the lag-only control gave 260 vs 259 with the excursion. Their command histories differed on 37, with just one changed run length on a quick arm. They are separate controls because the full intervention carries the elapsed simulation, bending and actuator state forward.

Using the learned calibration of an identical twin without changing the body at all yielded 167 fitted returns, eight fewer than the full intervention and nine more than CL1992. It preserved all 105 openings. Its advantage over CL1992 does not establish that those observations would be available for free. On the other 60 offers the twin tied the full motor at 139.

## Timing of the evidence

The [screen](screen.npz) selected opposite three-count shoulder and elbow movements. See [the practice choice](PRACTICE.md) and [signed continuation code](../../scripts/continual/small_excursion_screen.py). A ridge model uses rounded pre-movement and subsequent pitch readings with the exact issued references. The [public estimator](../../scripts/continual/small_excursion_predict.py) expects the first twelve completed intervals. The remaining wait costs another twelve reads. Neither of the larger signed continuations used as prediction targets is physically simulated in the acting lane.

Project the predicted response onto three scaled principal components. The [learned motor](../../scripts/continual/small_excursion_motor.py) interpolates seven direct rate vectors by normalized exponential distance to development centers. If the entire observed response is zero, use the unconditional fit. Keep CL1992 lateral displacement and CL1958 expiry checks. The initial eight candidates for [practice](teachers.npz) came from the earlier motors. For each fit use the same 112,896 simulation reissues and update the best local coefficients by [population search](../../scripts/continual/small_excursion_fit.py). The extra estimator for [in-play updates](../../scripts/continual/small_excursion_session.py) uses 3,072 practice records with and without the calibration. It changes rates once on active read seven from completed encoder and reference observations.

On the fresh 200 settings the mean absolute error for future signed response was 1.11 counts vs 2.59 with the training mean and 3.45 after swapping records. On 196 activations the predictor using ordinary play after the same movement gave 1.04 counts. The late predictor can be accurate and still miss the useful window. Compared to the unconditional fit with movement, pre-release calibration changed a command before the baseline second impact 186 times and rounded encoder readings 161 times. Using in-play measurements changed commands before that impact 150 times and encoders 61 times. Median time of first changed encoder relative to that impact was 168 ms early vs 30 ms late. On unexcited arms in-play updates changed only 56 encoder histories before that impact, with total returns tied at 264.

## Camera and actuator changes

These are overlapping checks. Each number is total powered returns / triples.

| Reused observations | Calibrated | Unconditional after movement | CL1992 | Learn from rest |
|---|---:|---:|---:|---:|
| First 60, ordinary | 94 / 13 | 74 / 8 | 70 / 8 | 78 / 8 |
| [Idle angle bias](bias.json.gz) | 95 / 9 | 95 / 11 | 92 / 13 | 96 / 12 |
| [More calibration noise](coarse.json.gz) | 91 / 11 | 74 / 8 | 70 / 8 | 78 / 8 |
| [Slower response and changed flex](payload.json.gz) | 74 / 11 | 70 / 10 | 68 / 9 | 69 / 10 |
| First ten, ordinary | 18 / 3 | 10 / 1 | 11 / 1 | 12 / 1 |
| [Full MJPG pair and hand](images.json.gz) | 19 / 3 | 10 / 1 | 11 / 1 | 12 / 1 |

A ±1.5° error in the idle estimate erased the relative advantage over blind movement, even though the absolute total rose by one. The moving cameras were unchanged. The noisier calibration lost three returns as forecast error rose from 1.10 to 1.38 counts. Slower response and changed flex pushed that to 1.79 counts. Those are assumed perturbations.

Across seven fitted MJPG settings the calibrated motor made 12 returns including one triple vs CL1992 at ten including one triple. Of the two weak fitted settings the calibrated motor opened once and only at 45 mm. All ten activated. The full-image comparison also changes the optical cue to the simulated hand-withdrawal test. Hold ambiguity and camera installation remain unresolved.

## What moved

In the 800 ms preparation before the 200 ordinary offers the issued sum of absolute pitch travel was twelve counts. Mean simulated joint travel was 10.63 counts on the same scale. Across all simulated integration samples the mean peak blade shift was 0.98 mm, maximum 1.52 mm. Mean peak lateral and vertical shifts were 0.49 and 0.86 mm. Mean peak change in face direction was 0.168°, maximum 0.252°. In the first 500 ms with targets back at zero the face continued traveling 3.07 mm on average and up to 5.12 mm. During the last 100 ms it still traveled 0.043 mm on average. At release the orientation returned to its initial value within numerical precision. Residual displacement averaged 0.026 mm and reached 0.120 mm. Residual speed reached 1.62 mm/s. Model return to near rest cannot establish that a real blade has stopped.

Mean movement, issued / actual simulated, sampled at 30 Hz. Preparation is separate from the two seconds of play including waits.

| Window | RMS speed, rad/s | RMS jerk, rad/s³ | Jerk per speed, s⁻² | Rapid turns/s |
|---|---|---|---|---|
| Calibration alone | .056 / .027 | 99 / 42 | 1759 / 1537 | 2.50 / 2.83 |
| Calibrated play | .254 / .183 | 182 / 101 | 709 / 542 | 10.02 / 8.35 |
| Blind play after calibration | .264 / .185 | 183 / 102 | 683 / 540 | 10.36 / 9.01 |
| CL1992 | .248 / .177 | 172 / 96 | 683 / 530 | 8.89 / 7.51 |
| Learn from rest | .250 / .178 | 177 / 97 | 700 / 533 | 9.35 / 7.81 |

Taking only the first 15 active intervals at measured speed within 10% of CL1992 by axis, measured jerk per speed was 562 vs 549 for the shoulder on 98 offers, 482 vs 471 for the elbow on 155 and 472 vs 464 for wrist pitch on 146. Pan and roll held fixed. During the half second of held final references on 196 activations, mean / maximum blade travel was 9.09 / 38.35 mm vs 8.17 / 37.96 mm with CL1992. Mean joint travel was 8.75 vs 7.76 counts in Euclidean path length. Maximum excursions beyond the start–end interval in the three pitches were 3.46, 4.38 and 2.05 counts vs 4.03, 3.64 and 2.02. All measured axis-specific statistics and reissues are in [the report](report.json.gz).

**Decision.** Retain this as a first-attempt simulation result. The better motion forecast and earlier response helped, especially on quick arms. The pulse and increased reversals are real costs in the model. Test retaining one calibration while the observed rebound changes. No hardware recommendation follows.

## Reproduction

Run `bash artifacts/cl2002_small_excursion/reproduce.sh --check` from repository root for [checksums](files.sha256), [input pins](inputs.sha256) and [tests](../../tests/test_small_excursion.py). For regeneration in an isolated checkout retain the Markdown and shell files here, start without the generated files and run the script without arguments. Python 3.12, NumPy 2.5.4 and OpenCV 4.12 as for CL1992. The [roster and simulator](../../scripts/continual/small_excursion_panel.py) use the prior CL1992 dependency tree. The [analysis](../../scripts/continual/small_excursion_report.py) replays exact commands from each actual starting actuator state. Archive bytes and timings may change on regeneration.

Recorded compute 491.95 CPU seconds for the original screen, practice, fits, pilot, panels and analysis. This excludes interrupted work before the restart, ad hoc inspection, testing and compiler subprocesses. Numeric work used CPU 1.
