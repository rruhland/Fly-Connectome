# CL858 · Desk experience made the next opening stroke rougher

[Protocol](PROTOCOL.md) · [Motor memory](../../scripts/continual/desk_return.py) · [Verification](../../scripts/continual/desk_return_score.py) · [Saved state](state.json.gz) · [Results](results.json) · [Tests](../../tests/test_desk_return.py)

**Only matching the number of control steps retained performance. Both transfers of measured motion produced much rougher opening strokes. Reject both for deployment.** Eight development starts per arm. The learner kept updating across starts. The baseline reproduced the CL710 actions, events and placements exactly.

| Memory at return | Legal returns per start | Total | Median | Zeros | Retention |
|---|---|---:|---:|---:|---|
| Table baseline | 2 1 3 1 1 2 2 4 | 16 | 2 | 0 | Yes, reference |
| Native, by step | 3 2 1 1 1 3 4 4 | 19 | 2.5 | 0 | Yes |
| Clock, by elapsed time | 1 2 1 4 0 5 3 2 | 18 | 2 | 1 | No |
| Confidence only | 2 2 4 3 1 1 1 1 | 15 | 1.5 | 0 | No |

Clock lost the fifth opening. Its gains of two over baseline and three over confidence both fell to −1 after excluding the largest paired gain. Native improved four starts, lost two returns in the third and tied the other three starts. Removing its best start left one extra return. Neither an independent roster nor an association control has verified this gain. All 68 legal arm shots received replies in native physics. Two unplayable feeds per arm added nothing. Every start ended with an arm fault. The independent recount checked contacts, legal landings, deliveries, restarts and conserved scores. Replay also verified the commands and carried history.

## Whole-arm motion at 60 Hz

The extra opening analysis is retrospective. Compare the exact same first 500 ms after the first request on each start with the same card and request time, before recovery. Compute [CL712](../cl712_motion_quality/README.md) speed and jerk per speed, median over starts. Count sign reversals above 3°/s, per axis, then sum. A reversal can be intentional. Command references and simulated joint movement are separate.

| Memory | Actual speed °/s | Actual jerk/speed s⁻² | Actual turns, pan / shoulder / elbow / wrist / roll | Reference turns | Whole play actual turns per moving s |
|---|---:|---:|---|---:|---:|
| Baseline | 143.9 | 877 | 0 / 8 / 3 / 10 / 0 | 34 | 24.59 |
| Native | 149.8 | 1571 | 0 / 50 / 64 / 8 / 0 | 155 | 34.24 |
| Clock | 148.2 | 1378 | 0 / 52 / 62 / 10 / 0 | 141 | 34.01 |
| Confidence | 143.7 | 889 | 0 / 8 / 3 / 10 / 0 | 32 | 24.87 |

Measured opening jerk per speed rose on all eight starts for both desk transfers. Over whole play, joints also moved after individual reference changes stopped. One or more reversals occurred in 100/105 baseline, 121/122 native, 120/123 clock and 103/111 confidence holds of at least 100 ms. These holds can occur while other joints move. No joining across feeds or extrapolation past the recording. This characterizes the simulator only. It cannot establish the cause of a real shoulder rebound.

## What crossed the switch

Take the saved [CL710](../cl710_return_labels/README.md) baseline inverse fit, then add the public three pitch encoders and issued references of the two [CL854](../cl854_response_recall/README.md) recall histories. Use all 18 offers including six waits, missed activations, supervised adjustments and the original two-second windows. A ten-count change maps to one command unit. Use 199,260 overlapping scalar labels by step or 111,078 by clock. Clock leaves odd horizons unchanged. Confidence transfers identical clock precision while preserving the initial table mean. Save, reload and update after return. The desk actor used separate table-derived experience, synthetic training and preparation. This tests the return of motor statistics only. The assisted forecast, table bank, direction logic, recovery and reused development roster preclude a qualification or unassisted continuous transfer claim.

One possible cause is that two consecutive changes can be recovered from their average and the second change alone. The coefficient on that final change at horizon two moved from +.467 to −.908 by step. The corresponding fourth horizon moved from +.171 to −.914 by clock. This algebra does not require observing the body. Check whether learning only from residual movement can protect the table inverse.

About 350.65 recorded CPU seconds for acquisition, games, native checks and final scoring. Clock controller p99 1.07 ms, full loop p99 28.71 ms. Under parallel load all roles exceeded the 16.67 ms full loop budget. Use the CL710 environment. Regenerate in a disposable checkout because CPU timing is recorded in hashed files.

```sh
python -m scripts.continual.desk_return -1
python -m scripts.continual.native_batch desk_return 0 1 2 3
python -m scripts.continual.native_batch desk_return 4 5 6 7
python -m scripts.continual.desk_return_score
python -m pytest -q tests/test_desk_return.py
```
