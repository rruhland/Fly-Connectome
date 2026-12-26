# CL1494 · Can the pitch joints trade movement through a return?

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/motion_alternative.py) · [Results](results.json) · [Tests](../../tests/test_motion_alternative.py) · [Transfer test](../cl1496_motion_transfer/README.md)

**Reject trading movement at fixed total pitch.** The stronger intervention changed the amount of lift requested across several successive contacts. A different common change for each release found 11 powered triples on livelier surfaces and four on lower rebound. The [attempt to learn that change](../cl1496_motion_transfer/README.md) from other installations lost hits.

## Hindsight feasibility

Use [CL1439](../cl1439_spin_ambiguity/README.md) archived online prefixes, 32 per history with repeated releases across histories. Leave the original first strike intact. At the **first public optical revision** change shoulder, elbow and wrist references by equal amounts. Then take that best common result and either improve it with more common changes or move one joint against another, preserving the selected pitch sum on every tick. Each stage uses eight batches of 64 proposals including elites. Median distinct proposals in the final two stages were 341 versus 337 on livelier and 256 versus 279 on lower. Smooth pulses are constrained by both 34-count bounds, eight-count step and step-change bounds, unchanged pan and roll, and the original stop time and position. One offer per history never revised and retained the archived commands.

Count from contact two with upward speed above 50 mm/s and rise at least 45 mm, stopping at the first failure. Search across factual and ±1 rad/s initial x spin. Evaluate the same actions under all three with a 20% shift toward CL1271 original elbow dynamics from the start. Each robust count requires all six on the same offer. This is a narrow perturbation of each spin, without sign reversal.

| History and movement | Factual hits | Robust hits | Robust runs reaching 1 / 2 / 3 / 4 / 8 | Robust hits on first offers |
|---|---:|---:|---|---|
| Livelier archived | 33 | 31 | 19 / 12 / 0 / 0 / 0 | 1, 2, 1, 2 |
| First common stage | 48 | 44 | 21 / 13 / 9 / 1 / 0 | 1, 3, 1, 3 |
| Further common changes | 52 | 51 | 21 / 14 / 11 / 4 / 0 | 1, 3, 1, 3 |
| Trade between joints | 49 | 44 | 20 / 13 / 10 / 1 / 0 | 1, 3, 1, 3 |
| Lower archived | 24 | 23 | 17 / 6 / 0 / 0 / 0 | 1, 0, 0, 2 |
| First common stage | 28 | 28 | 17 / 7 / 4 / 0 / 0 | 1, 0, 0, 3 |
| Further common changes | 28 | 28 | 17 / 7 / 4 / 0 / 0 | 1, 0, 0, 3 |
| Trade between joints | 28 | 28 | 17 / 7 / 4 / 0 / 0 | 1, 0, 0, 3 |

Further common changes gained 20 and five robust hits against the archives, with zero displaced. Trades gained zero and displaced seven versus further common changes on livelier, tying on lower. They missed the four-additional-pairs criterion on both. Two of the 52 factual common hits occurred with a stopped command and continued physical movement. On 142022 the fifth powered hit came 133 ms after expiry. On 142034 the fourth came 68 ms after. All 11 factual triples and four of five four-hit runs completed before expiry.

## Motion

Compare all five joints on identical 30 Hz intervals from activation to the first stopped read, pairing each command with the next reading. Report sums of reversals above 3°/s and medians of active RMS speed in °/s, jerk divided by speed in 1/s² and measured path over the next 500 ms in degrees. Extend the held target as needed. The measured simulation implements the original actuator filters and recurring disturbance. The historical maximum discrepancy over all nominal joint reads was below 2 × 10⁻¹⁴ degrees.

| History and action | Issued turns / speed / jerk per speed | Measured turns / speed / jerk per speed | Path in hold |
|---|---|---|---:|
| Livelier archived | 473 / 27.12 / 578 | 419 / 17.23 / 525 | 1.382 |
| Further common | 416 / 24.44 / 595 | 350 / 16.46 / 524 | 1.092 |
| Trade | 420 / 24.53 / 610 | 349 / 16.69 / 515 | 1.385 |
| Lower archived | 349 / 25.90 / 661 | 224 / 16.58 / 562 | .983 |
| Further common | 273 / 24.18 / 614 | 213 / 16.43 / 523 | .640 |
| Trade | 295 / 24.45 / 599 | 220 / 16.84 / 523 | 1.300 |

These are privileged search results with archived support and expiry after divergence. No regenerated cameras, online adaptation, safety change, real-arm result or skill retention test. The sliding solver reproduced all 548 historical contact records across 192 branches with maximum error below 2.3 × 10⁻¹³ in SI units.

## Data and reproduction

[Public inputs](public.json.gz) and [assisted labels](offsets.json.gz) are separate compressed JSON maps indexed by history and then string seed. In the [export](../../scripts/continual/motion_alternative_public.py) tick zero is activation. Public observations and encoder readings end at the first revision, with the original issued proposal in degrees. The last revision row also has its optical cue. The label arrays give three-axis changes in counts relative to archived pitch from that revision inclusive, through the last active command. Missing revisions have no labels. Never use an identity, future duration or privileged score as a feature.

In results, indices start at the CL1439 prefix. Each row stores activation `start`, first revision `cut`, first stopped tick `stop` and four options. The `pitch` arrays cover [start, stop) in counts. The `runs` ordering is factual, −1, +1 rad/s, then those three with shifted elbow response. Nominal hits store speed, rise, radius, time and height. The two generation steps used 39.59 and .79 CPU seconds. Rebuilding changes the recorded CPU time in results. Eight joint study tests passed with [CL1496](../cl1496_motion_transfer/README.md).

```sh
.venv/bin/python -m scripts.continual.motion_alternative
.venv/bin/python -m scripts.continual.motion_alternative_public
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_motion_alternative.py
```
