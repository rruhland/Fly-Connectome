# CL2036 · Checking learned drift with uncertain actuator timing

**Keep CL1992 as the reference.** On the nominal arm without an idle angle observation, [CL2032](../cl2032_drift_memory/README.md) made eight simultaneous triples versus four on the same 112 later offers. Six runs reached four powered hits, all in one setup. The new rule lost an opening and increased measured rapid turns by 9%. Its first accepted drift update alone made eight triples and one more total return than continuing the drift updates. The median remained zero.

[Protocol](PROTOCOL.md) · [Matched experiment](../../scripts/continual/lateral_confirm36.py) · [Summary](summary.json) · [Scoring](../../scripts/continual/lateral_confirm36_report.py) · [Inputs](inputs.sha256)

## Primary comparison without a calibrated angle

The [CL2031](../cl2031_pitch_field/README.md) paired proxy cameras have noise, missing exposures, latency variation, jitter, and a change of mount. The arm starts from stationary Ready every time. Each of 16 independent simulated installations has four offers on view A, two on B then two restored to A. No reset of the learned state during these changes. Only prior accepted public measurements and acknowledged encoder and command exchanges enter the update. The first of eight drops is identical across methods in each condition. A concurrent replay verifies all dense physics samples from every distinct issued trajectory.

Start counting consecutive powers with impact two. Require upward blade speed over 50 mm/s and simultaneously both 45 mm rise above impact and 45 mm separation along the moving face normal before the next impact, loss or expiry. Keep waits and late activation. Each row has 112 subsequent offers per method. These are matched sensitivities on the same 16 installations.

| Body without angle | Total stock → drift | Openings | Pairs | Triples | Fours | 50 mm triples | First update triples | Other setup's drift | Frozen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 62 → 81 | 43 → 42 | 15 → 19 | 4 → 8 | 0 → 6 | 4 → 8 | 8 | 3 | 4 |
| Earlier positive opening | 50 → 74 | 40 → 38 | 8 → 13 | 2 → 9 | 0 → 6 | 1 → 8 | 4 | 5 | 3 |
| Later positive opening | 70 → 89 | 42 → 42 | 22 → 21 | 3 → 11 | 1 → 8 | 3 → 9 | 8 | 6 | 5 |
| Desk | 93 → 103 | 51 → 45 | 23 → 26 | 7 → 15 | 5 → 10 | 6 → 12 | 10 | 3 | 8 |

Nominal and the two timing alternatives are [CL2019](../cl2019_receipt_court/README.md) response models after fitting earlier issued motion. Positive increases before the first decrease on each pitch have uncertain timing. Keep additional settling at zero on these three to avoid double counting. Desk uses the original CL1953 dynamics with settling. Stock and drift both retain CL1992 power learning, optically driven steering, activation gates, proposal and braking limits. Only drift adds the earlier optical velocity correction to its active steering target. The last three columns compare using only the first drift update, rotating available lateral readings to the next eligible history after the whole offer batch completes, and freezing learning. Original power feedback stays local except in the fully frozen method.

**Where the primary gain came from.** Five triples gained and one displaced versus stock. Two setups improved in net triples, leaving +1 after removing the best. A descriptive 95% interval across 10,000 paired resamples of installations was 0 to +11. Against drift transferred from a different setup the advantage of five triples came from one installation. Six pairs gained and two lost against stock. At the stricter 50 mm requirement the pair count fell from 11 to ten. Looking only at height above impact would count 126 versus 105 total powers and 77 openings each. The moving-face requirement exposes more failures.

All 19 extra simultaneous powers arose on speed-dependent moderate contact, 42 to 61, with lively contact unchanged at 20. Neither weak nor dissipative contact had a single qualifying opening on the primary body, across 28 later offers each. Across all laws the primary stock and drift runs produced ten powers each on first drops. On the next three familiar drops the totals were 27 versus 32. They were nine versus 13 on the unannounced remount, nine versus 12 on its second offer and 17 versus 24 when the first view returned.

## Evidence and motion

Without the angle image the primary arm registered 128 of 128, activated 119 and was late three times. The trace retained 2,940 horizontal marks from 7,482 delivered exposures. Of 116 accepted optical records 97 provided supported velocity change around an observed second low. A previous signal was available on 106 later offers, at least two on 86. A nonzero extra steering goal applied on 94. Of the 16 second offers with identical previous power experience, seven had altered integer commands before the earlier second contact. All seven had different measured pitch feedback during the rollout. In the offline contact audit 92 of the 97 estimates matched the sign of lateral velocity change. The optical turn appeared a median 56 ms after actual contact. The learner waits until after the offer.

Five-axis measured RMS speed on later offers was .148 vs .149 rad/s and jerk per speed was 336 vs 334 s⁻². Measured rapid changes in direction rose to 2.99 from 2.74/s, above the 5% tolerance. Issued turns rose to 4.87 from 4.46/s. On 15 speed-matched early movements on second offers, measured jerk per speed was 355 vs 359 s⁻². Mean blade-center travel during a further 500 ms holding the final command on activated drops was 4.43 vs 5.42 mm, maximum 29.52 vs 29.91. Positive transfers here would still need evidence of physical stopping, camera validity and recovery.

## Does starting-angle information change the result?

A separate camera condition rendered an unoccupied image at every Ready using the same side optics as the subsequent offer. CL1994 estimated its angle. Calibration accuracy under this model was favorable, with median absolute error .084° on the nominal arm. All 128 idle estimates were available. In the third condition the same estimates had a persistent ±1.5° error, balanced within each material group. The control never receives the true pose, error or installation labels.

With the ordinary image the nominal stock earned 78 powers and 11 triples. Drift earned 75 and ten, with no triple gains and one loss. The first-only drift variant made 81 and 12. The nominal measurement supplied 101 usable lateral records, of which 96 matched the sign of the simulated sideways velocity change. Good optical evidence alone did not establish a consistently helpful correction. CL2032's gain with a measured starting angle did not generalize to the three chronological timing assumptions under these remounted views.

| Idle estimate | Body | Stock → drift total | Openings | Pairs | Triples | 50 mm triples | Supported turns / 128 |
|---|---|---:|---:|---:|---:|---:|---:|
| Image | Nominal | 78 → 75 | 41 → 41 | 20 → 17 | 11 → 10 | 11 → 10 | 101 |
| Image | Earlier | 68 → 69 | 39 → 39 | 12 → 13 | 9 → 9 | 8 → 9 | 93 |
| Image | Later | 81 → 79 | 42 → 42 | 22 → 21 | 11 → 9 | 10 → 9 | 94 |
| Image | Desk | 96 → 99 | 49 → 44 | 29 → 28 | 12 → 15 | 11 → 12 | 93 |
| Image + error | Nominal | 63 → 77 | 42 → 43 | 15 → 18 | 3 → 6 | 3 → 6 | 97 |
| Image + error | Earlier | 54 → 68 | 39 → 37 | 8 → 12 | 2 → 6 | 2 → 6 | 93 |
| Image + error | Later | 75 → 83 | 42 → 42 | 23 → 20 | 4 → 9 | 4 → 9 | 93 |
| Image + error | Desk | 100 → 94 | 51 → 45 | 28 → 28 | 9 → 10 | 7 → 8 | 94 |

With the injected error the nominal gain of three triples came from a single installation. Repeated updates beat the first drift update by one triple. That advantage also vanished on omitting the strongest installation. None of the three camera conditions passed both the transfer and context checks.

## What seems to be happening?

An [exploratory audit](DIAGNOSE.md) used actual post-contact sideways velocities, withheld from the actors. Without angle support, on 85 matched nominal-arm offers with supported signals in both roles, median absolute sideways speed after impact two fell from 97.7 to 68.2 mm/s. On nine joint pairs with fourth impacts in both runs, median fourth contact radius fell from 50.2 to 29.1 mm. All five gained triples were previously missing a required contact before expiry. The single displaced triple lacked upward speed.

With a measured angle the same sideways speed comparison on 87 eligible offers was 71.5 vs 72.1 mm/s. With measurement error it was 92.9 vs 74.7 on 85. The pattern is consistent with learning to compensate an orientation error when present. It also suggests checking whether residual drift persists before increasing correction on a well-calibrated rig. These selected subsets can change with policy, so the [diagnostic data](diagnosis.json) cannot establish causation or justify calibrating or commanding a real arm.

## Reproduction

Run `bash artifacts/cl2036_lateral_confirm/reproduce.sh --check` at the project root to check the archives and [tests](../../tests/test_lateral_confirm36.py). The [portable manifest](files.sha256) covers source inputs. The original experiment lock contains duplicate absolute aliases inherited from earlier dependency lists. The script resolves them relative to the repository. To regenerate independently, use a clean copy retaining the Markdown, shell script and prior dependencies, without this study's generated archives, summaries or manifests. Run the same command without arguments. Timings and archive hashes may vary.

There were 5,921 distinct simulated episodes for 7,680 method and offer combinations. Identical current actors within an offer share that episode. Separate memory updates follow each role. Simulation and report CPU time was 349.64 seconds, with 2.79 more for the [exploratory comparison](../../scripts/continual/lateral_confirm36_diagnose.py), excluding tests, inspection and compiler subprocesses. These are simulation-only actuator and camera sensitivities. There is no new controller integration, launcher or device change.
