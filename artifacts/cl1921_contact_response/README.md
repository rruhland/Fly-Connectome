# CL1921 · Predict the blade speed while the arm is still moving

**The first visible rebound left enough time for the next commands to matter.** On the constant CL1916 ball, predicting the rehearsed movement's next rates reduced later mean absolute speed error at first eligible contact from 64.5 to 25.6 mm/s. The camera correction helped across four familiar blade responses. It failed during a hidden change to a different blade. Using these estimates to check the CL1916 movement decision preserved all choices and added no lifts. Keep the estimator for research only.

## What was available at the choice?

[Plan](PROTOCOL.md) · [Estimator](../../scripts/continual/contact_response.py) · [Guard](CHOICE.md) · [Evaluation](../../scripts/continual/contact_response_score.py) · [Records](results.json.gz) · [Summary](summary.json)

[CL1915](../cl1915_velocity_match/README.md) showed that even fast encoder movement could coincide with slow paddle motion. Its most accurate camera estimate used the true impact time and realized commands retrospectively. Here the estimate uses the first optical revision, **before its write**, approximately 85 ms before the first eligible contact on [CL1916](../cl1916_recognize_motion/README.md). Use the current horizontal image alignment from CL1904 and CL1910's prior 26.53 ms optical correction. Retain timestamps and separate absolute ball and blade centers. Two CL1909 alignments used the 55 ms fallback.

Learn the eight-tap joint response and 12-tap optical face response from completed releases within one history. Include the current observed prefix in the fit. The table-derived Ready initialization comes from the 60 preparatory joint reads and commands. Substitute measured encoder increments for known intervals. Initially assume the last issued target holds through impact. Estimate the resulting upward speed with the learned coupling at the revised optical horizon. The predictor sees no setup labels, hidden blade parameters, true collision clocks, future commands or later images. Truncating the trace and removing the decision's own command independently reproduced every input. No extra automatic probe or manual calibration.

We obtained 143 timely estimates on 144 offers, counting matched movements separately. The only inactive offer was CL1909's 190907. Eight no-drop controls supplied none. The 96 CL1916 histories of individual offers reuse 24 launches with two materials and two movements. Their two candidate movements have identical evidence through this decision. First use, later, switch and restoration scores use complete six-drop histories.

## The arm continued after the decision

[Follow-up](CONTINUE.md) · [Rate extrapolation](../../scripts/continual/contact_response_rates.py) · [Evaluation](../../scripts/continual/contact_response_continue.py) · [Records](continuation.json.gz) · [Summary](continuation_summary.json)

After the hold comparison, estimate the next five rates from the known practiced motor, initial optical horizon and elapsed reads. Freeze the fitted body response and tracking error over this short forecast. Apply approximate slew and travel bounds. This calculation never issues a command. Compare continuing the last rate, omitting the learned camera response, fitting only the latest movement plus the current prefix, and supplying realized future commands to the scorer only.

Mean absolute error in mm/s against local upward speed at the second collision. Each row has 20 later estimates. First use is separate, four per row except three for CL1909. Rigid and latest both use the same policy extrapolation.

| Panel and movement | First use | Hold | Last rate | Rigid | Latest | Carried | Actual writes supplied |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1916 constant, rehearsal | 73.5 | 64.5 | 44.8 | 45.4 | 26.7 | **25.6** | 26.0 |
| CL1916 constant, mixed | 72.8 | 70.3 | 42.1 | 52.4 | 27.7 | **27.9** | 26.9 |
| CL1916 speed dependence, rehearsal | 72.8 | 65.8 | 40.8 | 47.4 | 26.3 | **23.8** | 24.2 |
| CL1916 speed dependence, mixed | 68.7 | 63.7 | 50.2 | 55.5 | 26.3 | **28.7** | 26.6 |
| CL1909 rehearsal | 74.0 | 45.1 | 52.8 | 66.6 | 49.2 | **42.8** | 43.4 |
| Changed blade, rehearsal | 73.0 | 103.6 | 75.7 | 69.6 | 61.2 | **60.1** | 59.5 |

The later advantage over omitting the camera survived removing any single setup on all panels. On CL1916, rigid had lower error on every first-use row. The accumulated estimate failed the required 10% gain over latest. Using the opposite movement's rates gave 26.7 vs 27.9 on constant mixed. The evidence favors accounting for ongoing motion but gives limited support for predicting exactly which movement is running. A mean residual learned from absolute blade centers around earlier optical lows helped mixed, 27.9 → 19.8 and 28.7 → 19.1, but hurt both rehearsal rows and the changed blade. CL1909 later errors crossing the 50 mm/s threshold numbered six with the projected rates, two using the learned clock. No uniform solution.

## New responsive stress

[Generator](../../scripts/continual/contact_response_panel.py) · [Verification](../../scripts/continual/contact_response_verify.py) · [Films](stress) · [Independent scores](stress.json.gz)

CL1916 reused the four two-mode spectra in CL1909. Render all 24 CL1916 constant rehearsal launches and two holds with four alternative responses from preparation, varying only bending. Include zero coupling, a slow dominant mode, a faster one and split modes. At slots four and five substitute the next response, then restore the original. Each drop starts from its own Ready. The swaps are unannounced. Simulated stress only. The real coupled response, phase and camera calibration remain unknown.

Check frame delivery, actuator records, both mode triples and contact law. Independently reproduce every tape, pitch position and nominal contact and grade 13 timing offsets at both heights. All 24 starts active, both controls idle. Rehearsal fell from 35 to 24 powers, 20 openings and four pairs, 19 powers at 50 mm. Timing floors 21 and 18. All four failures occurred on one setup during its original slow response.

| Changed panel | Offers | Carried | Latest | Rigid |
|---|---:|---:|---:|---:|
| Repeats before change | 8 | 19.3 | 18.6 | 79.0 |
| Hidden change | 8 | 96.9 | 64.1 | 49.7 |
| First restoration | 4 | 68.3 | 140.4 | 90.4 |

Averaging over releases conceals this reversal. Even substituting exact future commands gave 95.3 mm/s during the change. Test a public warning from discrepancies between earlier predicted and observed blade displacements before trusting accumulated responses.

## Did the estimate help the choice?

For each of the four CL1916 material sequences use only the chosen movement to update both memories. Keep the original .70 material threshold. Check that the proposed mixed movement predicts upward speed over 50 mm/s and a ballistic rise of at least 50 mm. All CL1916 estimates made with policy continuation left the choice unchanged. Continuing the last rate also preserved every choice. The hold assumption instead lost triples on 191624 under steady speed dependence and 191617 after a switch, and rescued one pair on 191611 in the opposite order.

| Sequence | Material or continued movement, 45 / 50 mm | Floors | Pairs / triples | Hold, 45 / 50 mm | Rapid measured / issued, continued → hold |
|---|---:|---:|---:|---:|---:|
| Constant | 35 / 32 | 32 / 26 | 11 / 0 | 35 / 32 | 24 / 25 → 22 / 23 |
| Speed dependent | 47 / 44 | 45 / 43 | 17 / 6 | 46 / 44 | 36 / 48 → 30 / 39 |
| Constant first | 34 / 33 | 33 / 30 | 10 / 0 | 35 / 34 | 24 / 30 → 22 / 28 |
| Speed dependent first | 42 / 39 | 41 / 37 | 15 / 3 | 41 / 39 | 30 / 38 → 26 / 30 |

Powers count consecutive upward lifts above 50 mm/s reaching the specified rise from contact two before expiry. All CL1916 openings remain, no fourth power. Full per-slot, history omission, timed grades, speed, jerk per speed and tail comparisons are in both summaries. Motion uses common five-axis intervals. One steady speed sequence has 23 complete tails. With unchanged choices there is no motion improvement either. Prior bouncing practice, no evidence for transfer to a physical device, table-only acquisition or retention.

## Reproduction

[Tests](../../tests/test_contact_response.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and prior studies. Run from the repository root in a separate copy retaining all three plans and removing generated CL1921 outputs. Timing receipts and hashes can vary. Recorded successful CPU costs were 109.11 s for generation, 62.60 s verification, 21.06 s initial scores and 22.88 s continuation, 215.65 s total excluding inspection, failed startup, tests and an interrupted verification. The original exact comparison rejected a gain of .11000000000000001 vs .11. Verification used absolute tolerance 1e−14 for mode triples only.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 3 .venv/bin/python -m scripts.continual.contact_response_panel 26
for part in verify score continue
do
    taskset -c 3 .venv/bin/python -m scripts.continual.contact_response_${part}
done
taskset -c 3 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_contact_response.py
```
