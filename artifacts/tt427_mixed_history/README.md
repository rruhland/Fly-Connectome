# TT427 · Can real varied practice train the recurrent player?

TT427 asks whether the existing direct-joint player learns useful returns when its own physical practice includes the full TT381 mixed opponent. It starts at the exact TT425 exit and changes the mixture of actual experience, not the runtime motion representation. The comparison is the same acting architecture before and after the carried course. It does not compare the effect of matched further narrower training, mixing against not mixing different demonstration data in an offline fit, or assistance against no assistance.

## Results

The 48-point mixed course acquired one new genuine left opening return. It did not improve total or typical mixed play and lost narrower performance on this panel. Do not promote the final checkpoint over the entrance.

| Frozen teacher-free assessment | Entrant | After 48 mixed practice points |
| --- | ---: | ---: |
| 24 TT381 mixed points, legal returns / actual deliveries | 9 / 33 | 9 / 33 |
| Mixed legal returns with powered answer | 9 | 9 |
| Mixed zero-return points / median / at least five | 17 / 0 / 0 | 16 / 0 / 0 |
| Mixed untouched failures / touched faults | 11 / 13 | 9 / 15 |
| 16 TT256 narrower points, legal returns / actual deliveries | 20 / 34 | 11 / 26 |
| Narrower legal returns with powered answer | 19 | 11 |
| Narrower zero-return points / median / at least five | 10 / 0 / 2 | 11 / 0 / 0 |
| Narrower untouched failures / touched faults | 6 / 8 | 5 / 10 |

All 80 assessment points and 48 practice points reached a native point decision. The mixed pair deltas were one improved, one worsened and 22 tied (mean zero, paired bootstrap interval −0.125 to +0.125 returns per point). The narrower pair deltas were two improved, three worsened and 11 tied (mean −0.5625, paired bootstrap interval −1.50 to +0.1875). These small panels do not establish the magnitude of a population loss. Neither mixed role had an eligible far delivery failure. The narrower entrance had one such failure and the final had none. A separate no-prior-feed count captures requests without a legal inbound feed rather than penalizing the far player. One narrower opening could not be delivered in either role, so 15 were actually matched.

On mixed release **8150**, signed arm commands through far strike and the actual incoming flight match. The ball passed (x=-.322) m and (z=.992) m at the shared (y=-1.10) m line, but the final paid contact was higher (~1.074 m). The entrant touched and faulted. The final model scored, drew an actual powered answer, then lost that different next receipt. There was no lost exact mixed opening. On **8758**, both paid the exact first ball but the entrant returned one more subsequent, physically different arrival. The gain is local, not prolonged play or a new low-contact capability. There was no strict common later receipt, because the direct motions diverged after the identical incoming openings. On narrower **6726**, the same exact opening changed from paid and answered to a touched fault. Its whole point went from six scores to zero. All 24 mixed and 15 delivered narrower opening matches remain in the ledger.

| Mixed practice block | Paid / delivered | Paid and powered | Materially assisted, paid and powered | New signed control labels |
| --- | ---: | ---: | ---: | ---: |
| 1 | 27 / 39 | 27 | 25 | 849 |
| 2 | 27 / 36 | 25 | 23 | 855 |
| 3 | 22 / 33 | 21 | 20 | 737 |
| 4 | 27 / 36 | 26 | 24 | 819 |

The 112 invitations all changed a physically issued joint command. The teacher had material authority before contact on 92 paid answers, including 54 later receptions, 3 strict lower paths or attained contacts and 16 strict upper paths or attained contacts. Not every practice delivery was an extreme feed. The course contained 99 later legal deliveries, including 15 strict lower and 22 strict upper path-or-contact witnesses. There were five eligible far failures, separately from requests without a valid prior feed. Actual practice expanded the inherited 10,011 labels to 13,271. Physical play took about 255 simulated seconds and 507 worker CPU seconds. Teacher-free commands used zero candidate rollouts, and the median of point-level median post-camera decision times was about 1 ms CPU per control.

The additive direct readout acquired a local left return, but did not preserve broad and narrower ability together. Coverage of truly low paid examples remained thin. This test did not independently vary how old and new commands were blended, nor compare against an equal extra dose of the narrower law. The result argues against a larger copy of this same additive course as the next bet. It does not show that continued mixed practice or separate learned movement responses are generally ineffective.

## Course and assessment

The immutable [protocol](protocol.json) assigns 88 physically distinct measurements with independent launch and opponent streams. Four complete blocks of 12 carry the learner through TT381. The two disjoint teacher-free exams contain 24 TT381 mixed points and 16 narrower TT256 stock-opponent points. Each deck balances quartiles of the original **requested** opening lateral coordinate. Neither score nor valid far delivery is used to select measurements after assignment.

In practice, the direct recurrent student plays from the start. A real high-varied TT352 stock teacher can intervene at up to three camera-detected inward approaches per point, starting near \(y=-.505\) m. Invitations are probabilistic based on distance from observations of earlier earned movement. Joint commands before or outside a teaching window are the student's. Successful lessons are scored only in real native physics, and both official legality and an actual powered opponent reply admit motor rows. The labels are the first five signed issued joint actions relative to the fixed TT399 field. Public stereo, encoders, own command reference and fixed earlier recurrent state determine those corrections. Native contact time is used only offline to delimit already-rewarded examples, not as an acting input. Policy, probability and authority are unchanged within each block. A block with no materially overridden, paid and physically answered lesson stops acquisition rather than silently adding unrelated data.

Each new block adds weighted normal-equation statistics to the reconstructed TT423+TT425 experience, with the same ridge and readout. No backpropagation, planner distillation at test time, teacher queries, case IDs, action playback, or candidate rollouts are used by the assessment actor. Each tick issues one direct joint command, even for held games with no useful incoming feed. Update receipts, sufficient statistics and model files link every practice block to the specific next readout. No training decisions used either assessment.

## Replay

From the repository root in the supported MuJoCo environment, run the following. Completed full points are preserved when resuming a process. Both checkpoints use the same preassigned starts at each exam.

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt427_mixed_history seal
python -m scripts.experimental.tt427_mixed_history train
python -m scripts.experimental.tt427_mixed_history broad-entry
python -m scripts.experimental.tt427_mixed_history broad-final
python -m scripts.experimental.tt427_mixed_history narrow-entry
python -m scripts.experimental.tt427_mixed_history narrow-final
python -m scripts.experimental.tt427_mixed_report
```

The frozen evidence is in [results.json](results.json). The raw point tapes retain both sides' actual native events, targets and failures, plus signed commands. The separate TT381 per-role summaries are generated by its original unchanged native grading, and the report recomputes exact incoming fingerprints and common command prefixes. Match claims require both, which is stronger than matching a launch ID. Lower and upper counts refer to true physical path or contact witnesses, not a requested target or a predicted trajectory.
