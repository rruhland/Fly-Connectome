# CL1483 · Small table movements improve prediction without adding powered hits

[Locked protocol](PROTOCOL.md) · [Calibration and simulation](../../scripts/continual/drop_bridge.py) · [Scoring and verification](../../scripts/continual/drop_bridge_score.py) · [Tests](../../tests/test_drop_bridge.py) · [Calibration records](calibration.json) · [Computed results](results.json) · [Run costs](cost.jsonl)

**Reject this calibration for play.** Across four first drops the table probe reduced early encoder error by 28.6% relative to the unchanged player and 7.2% relative to a smooth movement of equal travel. Error fell against both on every setup. All four powered scores matched the unchanged player and the exchanged response. The extra movements increased joint reversals during play.

| Initial arm estimate | Powered hits by setup | Total | Median | Drops reaching 1 / 2 / 3 / 4 / 8 | Next encoder MAE, counts |
|---|---|---:|---:|---|---:|
| Original frozen | 1, 0, 0, 2 | 3 | 0.5 | 2 / 1 / 0 / 0 / 0 | 1.574 |
| Table endings | 1, 0, 0, 2 | 3 | 0.5 | 2 / 1 / 0 / 0 / 0 | 1.124 |
| Smooth equal travel | 1, 0, 1, 2 | 4 | 1 | 3 / 1 / 0 / 0 / 0 | 1.211 |
| Shoulder and elbow exchanged | 1, 0, 0, 2 | 3 | 0.5 | 2 / 1 / 0 / 0 / 0 | 1.866 |

## What the arm learned

[CL1480](../cl1480_recovery_scale/README.md) found no ordinary recovery windows matching both the requests and the preceding motion at bounce scale. Here six [CL916](../cl916_smooth_recovery/README.md) endings supplied a separate 2.8 s calibration probe on each simulated arm. Each ending yielded one nonzero pitch increment followed by two holds. The largest increment was seven counts. Add a reciprocal return and eight holds after each fragment. A second probe spreads each excursion over three writes in each direction. Both cover 20, 30 and 20 counts on shoulder, elbow and wrist. They differ in speed, hold time and distribution of changes. The smooth control retains the same table-derived endpoints.

Use the public 30 Hz receipts to update the broad table response once, in order. Both probes use the same prior and recursive update. Exchange the two fitted joint responses after the table probe for the association control. For each release start the physical session afresh and pass only the three sums of the first three response terms to the existing [CL1442](../cl1442_renew_motion/README.md) pitch controller. The camera and motor have prior bouncing practice. These are simulated first drops after explicit probing, without a physical transition from table play. They cannot establish zero-shot skill learning, improvement across drops, table retention or readiness for a real arm.

## Where the score changes

Use the original spinning [CL1420](../cl1420_as_placed/README.md) conditions. Compare each fitted eight-tap response on the first six active transitions of the same frozen player's receipts. Keep these diagnostic predictions separate from the three values used by the motor. The table response changed issued pitch on all four first drops at ticks 6, 7, 5 and 6 relative to release. The first change reached five counts. Every initial collision was unchanged. Every release activated. Three ended at the edge and the second settled in each condition.

Count consecutive powered contacts from encounter two, requiring face speed above 50 mm/s and at least 45 mm rise. No hits gained or displaced against frozen or exchange. Table calibration lost the third setup's only powered hit relative to smooth calibration. On seed 142019 the second rise was 34.523 mm frozen, 41.728 table, 45.055 smooth and 28.614 exchanged. The smooth margin is only 0.055 mm. At 40 mm both calibrated players score four. At 50 mm both score three. The table improvement in early prediction survives removing any setup, while the powered score fails the screen against every control.

Over the same 3.07 s of active exposure summed across four drops, use all five joints from the read before common activation through the last shared active read. Report summed path and reversals plus median active RMS speed and jerk divided by speed. Angles are degrees and time is seconds. Reversals use the [CL712](../../scripts/continual/motion_quality.py) 3°/s threshold. Figures below exclude the probe itself.

| Estimate | Issued path / turns | Measured path / turns | Issued speed / jerk per speed | Measured speed / jerk per speed |
|---|---:|---:|---:|---:|
| Original frozen | 57.58 / 42 | 41.75 / 27 | 27.97 / 630 | 17.64 / 473 |
| Table endings | 57.27 / 50 | 39.51 / 31 | 25.77 / 664 | 17.55 / 514 |
| Smooth equal travel | 57.11 / 48 | 39.13 / 31 | 24.60 / 652 | 17.86 / 540 |
| Exchanged | 54.78 / 39 | 38.17 / 27 | 26.23 / 700 | 15.42 / 571 |

## Verification

The four archived first drops supply the unchanged comparison. Twelve new drops replay the same release conditions in full camera feedback. Check every pair for matching public observations and encoder readings up to and including the first changed action. Refit the calibration by a separate dense solve. Replay every actuator history, including preparation, and independently reconstruct all 1,200 decisions on the 16 release traces using the CL1442 checker. All checks and eight tests passed. The results pin 454 local files, including the parent manifest, plus the historical public Desk recording. The results SHA-256 is `613510259edd891a07bd4f0919a17936544bdfd22049b91a560848360ffb4bc9`.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_drop_bridge.py
.venv/bin/python -m scripts.continual.drop_bridge_score --verify
```

For generation in a separate checkout retaining only this directory's protocol, run `.venv/bin/python -m scripts.continual.drop_bridge --record` and then `.venv/bin/python -m scripts.continual.drop_bridge_score --record`. The cost log includes machine-dependent CPU time. Generation used 75.37 single-core CPU seconds, scoring 0.95 and final verification 23.73, including child processes. A prior complete scoring and verification pass used 22.98 s and a final offline report check used 1.46 s. Total 124.50 s before rounding individual figures, excluding tests and inspections. No follow-on tuning, hardware, live player or table-controller changes.
