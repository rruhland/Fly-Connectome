# CL2052 · Learning from the first visible sideways deflection

**Keep the previous motor as reference.** The first-turn update increased 45 mm pairs from seven to nine on the nominal signed arm. A single simulated installation supplied both gains, completely frozen feedback achieved ten, and exchanging the measured drift across setups left the same pair count. The new readout reduced post-command travel on all three assumed arms. The specific contribution of drift to repeated bouncing remains unresolved.

[Plan](PROTOCOL.md) · [Practice](PRACTICE.md) · [Comparison](TRANSFER.md) · [Public update](../../scripts/continual/adaptive_drift52.py) · [Results](summary.json)

## What is learned

[CL2032](../cl2032_drift_memory/README.md) waited for horizontal support across a second optical turn. Use the first one instead, via a guarded [CL1992](../cl1992_edge_return/README.md) record after an attempt. Fit horizontal speed separately to at least three side observations in each 12–147 ms interval on either side of the turn. The response is outgoing horizontal speed less .65 of incoming speed, divided by estimated vertical speed change, then corrected for the sum of measured pitch displacements near that time. The method assumes 40 ms camera age when interpolating encoder samples. Its estimate can absorb spin, friction, projection and timing errors.

Retain a quality-weighted mean of that response, the apparent vertical rebound ratio and an encoder lag contrast with .74 retention per usable record. With no usable history the new adjustment is zero. After evidence arrives, these three values and a constant modulate the feedback from current marks, vertical speed and gap, pitch positions and changes. Apply three direct bias adjustments bounded by tanh before the regular [CL2039](../cl2039_response_rate/README.md) feedback and limits. Preserve CL1965 paired onset, stopped Ready, within-attempt motion, absolute reference and expiry rules. Act only on current public readings, earlier receipts and observed history in **free-drop simulation**. Paired onset can trigger on held motion. There is no release permission or physical motor integration.

[Acquisition bank](BANK.md) · [Practice code](../../scripts/continual/adaptive_drift52_fit.py). Of 256 independent synthetic setups the first baseline offer produced 244 activations, 244 usable ordinary readings and 243 new measurements. Keep all 1,536 later releases, of which 1,479 had a paired cue through read nine. For speed, practice uses delayed projections after the observed onset. Offers with missing initial history cannot change their rates and are excluded from sampled batches. Use 192 generations with 24 proposals, 40 subsequent examples each, plus original and mean controls on each batch. This is 199,680 simulated trajectories with reuse. Select by population rank and keep the final mean, without backpropagation.

In 64 other settings, 61 first offers yielded a measurement and 363 of 384 later releases had a timely training-sensor cue. Fast-projection opening / pair / triple / four counts were 197 / 36 / 8 / 3 for the original, 193 / 35 / 9 / 4 for learned, and 193 / 35 / 4 / 3 with reversed drift. The following comparisons use full responsive paired projection, with each role following its own history.

## Reconstructed free drops

Eight previously seen [CL2049](../cl2049_desk_stress/PROTOCOL.md) hypotheses, each with the same eight ordered releases. The three actuator panels are alternatives for those same data. Each role activated on 54 of 64 offers with no late starts and 54 usable measurements. The learned roles had history on all 56 later offers. Each table entry counts openings, pairs and triples, followed by 50 mm pairs. Credit a consecutive run from physical encounter two with blade speed above 50 mm/s and simultaneous vertical rise and clearance over the moving blade of at least 45 mm by expiry. No four-run occurred.

| Role | Nominal | Faster opening | Slower opening |
|---|---|---|---|
| Ordinary CL2039 | 36 / 7 / 0 · 5 | 29 / 7 / 0 · 6 | 36 / 11 / 2 · 9 |
| Fully frozen between attempts | 36 / 10 / 0 · 8 | 31 / 6 / 0 · 5 | 35 / 8 / 1 · 5 |
| Learned | 38 / 9 / 2 · 7 | 29 / 8 / 0 · 7 | 36 / 11 / 2 · 9 |
| Frozen after first usable drift | 36 / 10 / 1 · 8 | 28 / 10 / 0 · 7 | 35 / 11 / 1 · 9 |
| Zero lateral input | 38 / 9 / 0 · 6 | 30 / 7 / 0 · 6 | 37 / 11 / 2 · 8 |
| Reversed lateral input | 36 / 9 / 1 · 6 | 30 / 6 / 0 · 5 | 36 / 11 / 0 · 9 |
| Exchanged lateral measurements | 38 / 9 / 1 · 6 | 29 / 8 / 0 · 7 | 36 / 11 / 2 · 10 |

* On nominal, learned gained two pairs with no losses vs ordinary. Faster gained two and displaced one. Slower gained and displaced none. Deleting each strongest installation left 0, −1 and 0. First-only did as well or better in pairs on all three. Learned produced two nominal triples where ordinary had none. Zeroing drift kept both pair gains but removed both triples. All installations had positive drift estimates from the first measurement, so exchanging associations among valid earlier readings tested only their magnitude in that round.
* On nominal, 46 commanded and measured trajectories changed vs ordinary. Of the 46 rounded changes, 33 occurred before the ordinary second encounter. Exchanging the new drift term changed 35 trajectories, yet no pair win changed. Mean second-contact radius over 52 common second impacts was 31.1 mm vs 31.2 mm ordinary. Mean simultaneous height was 54.2 vs 53.7 mm.
* Nominal measured rapid turns changed from 3.65 to 3.36 per second, jerk per speed from 371 to 376 per second squared and 500 ms held travel from 9.24 to 6.87 counts. On 53 first-15-read windows matched within 10% speed the turn rates were 9.47 and 9.43. Held travel on the faster and slower arm changed from 8.13 to 7.21 and 8.86 to 6.69. Comparing against fully frozen exceeds the 5% jerk-per-speed limit on all three.

## Independent mixed-sign setups

The exploratory transfer rule led to 24 new installations with eight offers each. Every role activated 190 times on 192 releases. Learned had earlier evidence on all 168 later offers. It earned **127 / 28 / 6** openings / pairs / triples vs 122 / 29 / 5 ordinary, 133 / 25 / 5 frozen and 128 / 30 / 6 first-only. It gained six openings and displaced one vs ordinary, but gained one pair and displaced two. Removing the most favorable setting left −2 pairs vs ordinary and zero vs frozen. Learned and ordinary each scored 21 pairs at 50 mm. Measured rapid turns went from 4.66 to 4.50/s, jerk per speed from 421 to 426 per second squared and held travel from 8.71 to 8.30 counts.

Zero lateral had 126 / 28 / 5, reversed 126 / 28 / 4 and exchanged 125 / 28 / 7. The exchange changed 160 rounded trajectories relative to learned. Mean second radius was 29.08 mm for both ordinary and learned across 189 shared encounters. The first observation gave reliable coverage, but the new policy did little to move contacts away from the edge. There is insufficient evidence of a repeated-bounce gain from matching a prior drift estimate to the right setup. Stop before a raw camera comparison. Test a displacement tied directly to lateral evidence in setups that present the same incoming flight with opposite tendencies.

## Reproduce and inspect

[Replay](../../scripts/continual/adaptive_drift52_report.py) · [Tests](../../tests/test_adaptive_drift52.py) · [Files](files.sha256)

Use the CL2049 environment with prior studies present. From the repository root check recorded results with the following command. For a new recording in a separate copy, retain only Markdown and shell files in this study's artifact directory and omit `--check`. Generation times vary. The summary's score arrays give total then numbers reaching 1, 2, 3, 4, 8. Movement vectors are speed, jerk, jerk per speed and rapid turns per second. Matched means list learned first. Second-contact vectors list lift, radius and simultaneous height in mm/s and mm.

```sh
bash artifacts/cl2052_adaptive_drift/reproduce.sh --check
```

The timing, exposure and actuator assumptions are simulated. The use of earlier fitted settings provides context for additional development, without new physical evidence. We verified the full optical and encoder histories by public reissue of 161,280 calls, including all roles, across 2,352 distinct simulated trajectories. Timed banks, practice, projection screen, full simulation and reissue used 368.87 CPU seconds, excluding compilation, tests, inspection and the 0.43 CPU second preflight check.
