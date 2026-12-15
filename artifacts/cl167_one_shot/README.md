# CL167 · From one table stroke to an immediate wrist-only drop

[Watch every drop following a fault](after-faults.mp4) · [Plan](PROTOCOL.md) · [Native table games](../../scripts/continual/single_table.py) · [Transfer](../../scripts/continual/single_drop.py) · [Checks](../../scripts/continual/single_drop_score.py) · [Results](results.json)

One public table measurement was enough to keep **15 of 16** new simulated drops going until the two-second cap. The same controller with a frozen visual calibration learned from earlier table games kept all 16 going. Both used a designed wrist-only bounce behavior with adaptation locked. The transferred skill was estimating how much to correct the tool angle. Neither player learned how to bounce from scratch.

| Memory used after switching | Median first-flight drift, mm | Median rise, mm | Consecutive flights summed | Active at 2 s |
|---|---:|---:|---:|---:|
| One measured table impulse | 17.2 | 132.7 | 83 | 15 |
| No correction | 68.1 | 121.8 | 51 | 8 |
| Direction only, fixed .12 rad | 49.6 | 131.1 | 38 | 2 |
| Earlier CL141 visual calibration | 15.4 | 137.7 | 88 | 16 |

All 64 trials earned the first apex. Drift is horizontal travel from first contact to that apex. Both panels passed the preregistered test against zero and direction alone, each with seven improvements in eight paired releases against each control. Against the visual prior the single write improved nine and worsened seven, with worse overall median and mean. No demonstrated advantage over a calibrated view.

## What was learned

For each new opening, estimate blade pose from encoders via TT1065, subtract incoming velocity from the CL166 fifth outgoing velocity brought back to separation, then measure the impulse direction relative to the expected face and its wrist-roll derivative. Apply that scalar in the tool coordinates of the bounce controller. Reinitialize between histories, with no supplied mount angle or feedback from earlier drops. This tests estimation from one example using a designed geometric rule.

- All ten legal openings produced a measurement. Nine improved drift relative to no write and one worsened.
- Five of six failed openings produced a measurement. All five improved drift relative to no write. The unreadable fault kept zero. Its drop terminated early. The median over six went from 108.5 to 19.6 mm. The visual prior did better on five of six. Outcomes are uneven across tool sizes, so the difference between groups cannot be attributed to the reward.
- Median angle error was .00386 radians on 15 corrected fifth readings and .03724 on the raw fifth. Corrected first was competitive at .00367 on 16. The missing fifth stayed missing under the registered rule.

## Checks and reproduction

Four physical blade rotations, two new simultaneous changes of physics per rotation and two releases per pairing. The table game uses stereo and the drop uses a wrist RGB view with matching blade geometry. Ball, paddle and actuator dynamics change. The simulator has a specific camera pose and ideal color segmentation. No hardware was operated. Table games ran to completion, but only the first playable stroke furnished the estimate. Two unplayable feeds preceded a first stroke. After correcting an indexing error the same 16 games were rerun, with all point data identical except timing. Each drop had identical initial views across controls, a public command reissue and a second native replay with collision checks. The retained runs used 330 CPU seconds excluding allocation, startup, scoring and superseded attempts.

From the project environment set PYTHONPATH=.:src, MUJOCO_GL=egl, LP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. Run python -m scripts.continual.single_drop_score to verify the existing archive. For a clean reconstruction use the committed allocation and empty output folders, then run scripts.continual.single_table and scripts.continual.single_drop as modules in order with each slot 0 to 3. Preserve the committed protocol. Recorded timings and checksums will differ.
