# Does a longer windup buy a later, faster face hit?

**No improvement in tolerance on these practice flights.** The full drive gained two nominal legal returns on 31 deep approaches. Only two of its seven winners still returned both small perturbations. A separate pose screen suggests there is often room for a later touch, with much less room for the speed needed to clear the net and stay on the table.

## Paired practice

[TT2240](protocol.json) used only the first 31 training approaches of [TT2102](../tt2102_deep_drill/). Both teachers start from the same optical onset and use the same proposal budget and TT2162 face objective. The previous movement pursues the earlier preparatory stroke for six controls. The new one stages pan, shoulder, elbow, wrist and roll separately from onset. It drives the first four axes at up to 0.8 normalized command and roll at 38% of that rate. Each teacher selected one stroke after four batches of 24 trials. Sixteen further probes include the selected movement. Teacher scoring uses native contact measurements. No search runs in the player.

| Teacher | Touched | Face | Legal | Also legal at both ±1 mm | Median contact tick | Median normal speed |
|---|---:|---:|---:|---:|---:|---:|
| TT2162 | 30 | 30 | 5 | 3 | 18.06 | 1.40 m/s |
| TT2240 | 27 | 24 | 7 | 2 | 17.50 | 1.20 m/s |

[TT2241](../tt2241_drive_audit/summary.json) rechecks the original native contacts and scores. Timing and speed medians use all touches. For the paired test we varied only incoming height at onset and kept the same commands. Nominal success requires a face hit and a paid return. Both perturbed cases must earn returns. The original survivors were indices 4, 24 and 29. The new ones were 13 and 23. Stop before distillation because the thresholds of ten nominal and five paired wins were missed.

## How late could the arm meet the ball?

[TT2242](../tt2242_late_window/protocol.json) followed actual no-arm native paths from the same incoming states. We sampled 524,288 postures, half near the lower stops. For nearby candidates, select a roll to aim an upward drive, then test a front-face crossing within 65 mm of blade center between adjacent native steps. Each row adds the indicated constraint. Gains compare the latest qualifying time against the actual TT2162 touch, in 60 Hz control steps.

| Added constraint | Some candidate | Comparable touch | Median gain | Gain ≥2 |
|---|---:|---:|---:|---:|
| Static geometry | 31 | 30 | 2.13 | 16 |
| No-load travel from onset | 31 | 30 | 2.13 | 16 |
| Approximate legal drive at ≤2.1 m/s normal speed | 23 | 23 | 0.12 | 0 |
| Joint speed and remaining travel | 16 | 16 | 0.70 | 0 |
| Shoulder and elbow ≥0.04 rad off lower stops | 13 | 13 | 0.34 | 0 |

Rows have different denominators. The [screen](../tt2242_late_window/summary.json) ignores actual blade motion during crossing, clearance, coupling and inertia. It samples one roll family and estimates slip and drag. It cannot rule out other strokes. Zero of the ten requested later candidates passed the joint speed screen. Keep native game physics unchanged.

## Reproduction

Run from the repository root in the existing virtual environment with PYTHONPATH=.:src and one BLAS thread. From clean output directories run the following modules with python -m under scripts.experimental in order.

1. Run tt2240_full_drive design then run with slots 0 through 3.
2. Run tt2241_drive_audit without arguments.
3. Run tt2242_late_window without arguments.
4. On the saved artifacts run pytest -q tests/test_tt2240_full_drive.py for public command reconstruction, contact summaries and crossing geometry.
