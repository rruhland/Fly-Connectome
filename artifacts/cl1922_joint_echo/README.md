# CL1922 · Can the arm reuse its own recent motion?

**A fourth powered lift transferred to one later setup only when we forced a particular correction.** That correction lost five earlier powers elsewhere. The shared learner tied the previous 78 powers and issued more abrupt turns. On one release, fitting separately with hindsight found five lifts at every timing offset. Keep the result as evidence of mechanical opportunity. Do not promote either controller.

[Primary plan](PROTOCOL.md) · [Rate memory](../../scripts/continual/joint_echo.py) · [Training](../../scripts/continual/joint_echo_fit.py) · [Fit](fit.json.gz) · [Reissue](../../scripts/continual/joint_echo_score.py) · [Scores](results.json.gz)

## A short motor memory

[CL1798](../cl1798_cycle_reserve/README.md) found that three lifts often used nearly all available pitch travel. Would reusing a successful motion help restore it? Learn a linear readout of the last eight **issued** increments on each joint, including what survived rounding and clipping. This memory updates every 30 Hz read and begins empty each drop. All three pitch joints share the same eight weights. Add smooth phase features and their interaction with each joint's ongoing response estimate. The residual begins after the opening forecast plus two reads. No supplied period or per-release plan. The initial movement uses [CL1911 mixed](../cl1911_third_cycle/README.md), so the controller already has bounce practice.

Train by elite selection for 64 generations with the same random perturbations and simulation exposures for the full model and the time control, which has no history weights. Both have the CL1911 response observer. The objective rewards continuous margin on speed-dependent training contacts, fourth powers and earlier hits, penalizing movement cost. Simulator contact outcomes and law inform training only. Evaluate with original activation, camera observations, pan, roll, expiry and limits. Recompute pitch movement, blade response and collisions. Check the original [CL1918](../cl1918_inertial_rate/README.md) baseline commands, nominal contacts and timing grades. Rebuilding the lag contribution independently from the issued rates reproduced the live commands on all 96 offers.

These are development replays of 48 [CL1902](../cl1902_repeat_damping/README.md) and 48 [CL1916](../cl1916_recognize_motion/README.md) mixed offers, with 24 paired releases and two impact laws per panel. Every film was already active. No waits among these offers and no new no-release trials. Same four setups within each panel, separate setups between panels. The first four drops in each CL1902 sequence supply practice. Incoming images, timing and stopping after changed motion could differ with responsive rendering. No hardware, table-only acquisition or retention evidence.

## Shared movement on both laws

Count consecutive lifts from the second physical contact, before expiry, with speed above 50 mm/s and at least 45 mm rise. Also grade 50 mm rise. Floors sum each offer's minimum over 13 timing shifts from −10 to +10 ms. No run reached eight. The first four counts are numbers reaching each length.

| Panel and readout | Powers 45 / 50 | Floors 45 / 50 | Reach 1 / 2 / 3 / 4 | Median |
|---|---:|---:|---:|---:|
| Practice, mixed | 59 / 53 | 54 / 45 | 32 / 17 / 10 / 0 | 2 |
| Practice, time | 59 / 53 | 54 / 45 | 32 / 17 / 10 / 0 | 2 |
| Practice, live history | 60 / 49 | 53 / 44 | 32 / 17 / 10 / 1 | 2 |
| Later CL1902, mixed | 30 / 26 | 27 / 22 | 16 / 9 / 5 / 0 | 2 |
| Later CL1902, time | 30 / 26 | 26 / 22 | 16 / 9 / 5 / 0 | 2 |
| Later CL1902, live | 30 / 25 | 28 / 22 | 16 / 9 / 5 / 0 | 2 |
| CL1916, mixed | 78 / 72 | 74 / 66 | 48 / 24 / 6 / 0 | 1.5 |
| CL1916, time | 79 / 72 | 74 / 66 | 48 / 24 / 7 / 0 | 1.5 |
| CL1916, live | 78 / 73 | 71 / 65 | 48 / 23 / 7 / 0 | 1 |
| CL1916, remove history weights | 78 / 72 | 73 / 66 | 48 / 24 / 6 / 0 | 1.5 |
| CL1916, borrow history | 79 / 73 | 73 / 65 | 48 / 24 / 7 / 0 | 1.5 |
| CL1916, freeze observer after Ready | 78 / 72 | 74 / 66 | 48 / 24 / 6 / 0 | 1.5 |

On practice 190221 speed, the live version produced rises of 76.6, 72.9, 79.0 and 50.4 mm. All 13 shifts cleared 45 mm four times, eight cleared 50 mm. Removing the lag terms erased that fourth. Borrowing issued rates from a different practice release with the closest opening forecast reproduced it on 12 shifts. Freezing body learning reproduced four at 50 mm on every shift. All three pitch commands reached −34 counts. Rapid turns increased from 3 to 5 measured and 0 to 3 issued.

On CL1916, the shared readout changed all 48 command tapes. It gained a third lift on 191614 speed but lost a second on 191615 constant. The two changes cancel within one setup. The time control and borrowing kept the gain without the loss. On 191604 speed, live reached four on six shifts, excluding nominal. On first offers of the eight histories mixed and live earned 14 practice powers and 11 transfer powers each. The first of the two later CL1902 offers gave 15 each.

| CL1916 movement | Rapid turns | Speed °/s | Jerk per speed s⁻² | Mean tail ° |
|---|---:|---:|---:|---:|
| Mixed | 83 / 109 | 20.26 / 27.40 | 534 / 617 | .582 |
| Time | 83 / 109 | 20.48 / 27.38 | 535 / 618 | .542 |
| Live | 86 / 133 | 20.40 / 26.94 | 542 / 620 | .546 |
| Remove history weights | 91 / 111 | 19.93 / 27.00 | 537 / 613 | .769 |
| Borrow history | 87 / 117 | 20.40 / 27.02 | 541 / 616 | .510 |
| Freeze observer | 76 / 131 | 20.56 / 27.23 | 540 / 614 | .573 |

Measured / issued over five joints during the same active windows within each film. Mean measured travel for 500 ms after expiry includes simulated extensions and excludes 191604 speed where the tape ended at the stop. Practice rapid turns went 35 / 51 to 37 / 62, later 19 / 22 to 21 / 36.

## Can the same readout reach four with hindsight?

[Diagnostic plan](DIAGNOSTIC.md) · [Search](../../scripts/continual/joint_echo_diagnostic.py) · [Records](diagnostic.json.gz) · [Chart](../../scripts/continual/joint_echo_plot.py)

![Fourth lift transfer across simulated drops](transfer.png)

Fit each speed-dependent drop independently with simulator feedback. Robust fourths for history vs time were 5 vs 4 on 16 practice drops, 3 vs 3 on eight later offers, and 4 vs 2 on 24 CL1916 offers. History gave five nominal lifts on 190205 and 191604, with all 13 shifts reaching five on 191604. Only two of 48 speed drops had any history finalist with a robust fourth, every earlier mixed grade and no increase in either rapid-turn count. They were 190206 and 191604. No impossibility follows from a failed search.

Copying the previous offer's individually fitted weights within its setup gave three robust fourths in 20 CL1902 opportunities and zero in 20 CL1916. Choosing a single practice fit by overall utility selected 190204. That solution reached no later fourth. Of all 16 individual CL1902 practice fits applied before the second cue, four yielded a robust fourth on 191606 speed. None reached that standard on another CL1916 release. The previous drop cannot reliably supply the next movement.

## Was there still time to use new information?

[Exploratory plan](LATE.md) · [Late readout](../../scripts/continual/joint_echo_late.py) · [Timing and control records](late.json.gz)

After observing the transfer matrix, try enabling the residual only at the second optical low. Learn the weights to reuse and a gate on apparent outgoing speed from the 32 practice offers. Selection chose the 190201 fit at or above 1.15 m/s. This produced 61 vs 59 powers and two robust fourths on practice. Later CL1902 gave 30 vs 30 and one changed movement. All 48 CL1916 cues were present, but the maximum estimate was 1.009 m/s. The learner changed nothing. Reversing the gate or removing it on CL1916 yielded 74 powers and 195 / 364 rapid turns. Selecting a fixed fit on practice for use at every cue gave 78 powers, 71 timing floor and no fourth.

| CL1916 mixed opportunity | Pre-expiry contacts | Cue before contact | Median lead, reads | Median available writes | Forced first difference before contact on forced path |
|---|---:|---:|---:|---:|---:|
| Second powered-lift opportunity | 37 | 33 | 1.50 | 2 | 18 / 37 |
| Third | 26 | 26 | 6.12 | 7 | 23 / 23 |
| Fourth | 21 | 21 | 8.60 | 9 | 19 / 19 |

Lead uses the actual first available public cue and physical contact on the mixed path even when the contact failed the grade. Count potential writes from that read through the last allowed read strictly before contact. The final column uses the changed path, where contacts can disappear. These counts bound opportunities to act. A write need not change the physical blade before impact.

On 191606 speed, the apparent departure was .964 m/s. Forcing the 190201 fit changed the first eligible write on read 18. It left 3, 9 and 15 writes before encounters at 20.2, 26.4 and 32.9 reads, clearing both rise thresholds four times on all shifts. Applying that fit on every cue lost a pair on 191615 constant and triples on 191611, 191617, 191622 and 191624 speed. The cue was timely for a later change, but its magnitude did not transfer as a way to choose. The correction still spent substantial movement.

## Reproduce

[Tests](../../tests/test_joint_echo.py) · [Checksums](files.sha256). Use a separate copy with the three plans present and the generated outputs of this study absent. From the repository root use the [CL1725 environment](../cl1725_preparation_effect/README.md). Recorded fits, reissues, diagnostics, late comparison and plot used 204.14 CPU s.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
for part in fit score diagnostic late plot
do
    taskset -c 1 .venv/bin/python -m "scripts.continual.joint_echo_$part" || exit 1
done
taskset -c 1 .venv/bin/python -m pytest -q tests/test_joint_echo.py
```
