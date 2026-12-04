# Preserve the learned early controller and teach the remaining joint movements

**Primary result.** On 24 fresh full streaks, the new direct arm returned 120 balls, versus 99 for TT487. The median rose from 3 to 3.5 with three immediate arm faults in both conditions. Fourteen paired streaks lengthened, seven shortened and three tied. The opponent physically answered 119/120 and 97/99 legal returns respectively. It carried the arm's score across won points. On the earlier independent TT489 roster, the new arm paid the opening on **all 24 starts**, including all four previous zeros. Its median stayed at four. Nine previously tested streaks shortened, including a 22-return streak that fell to four.

| Preassigned full streaks | Arm | Total | Median | Zero | Best |
| --- | --- | ---: | ---: | ---: | ---: |
| 24 fresh | TT487 | 99 | 3 | 3 | 13 |
| 24 fresh | TT503, conditioned on update age | 120 | 3.5 | 3 | 23 |
| 24 historical TT489 starts | TT487 | 119 | 4 | 4 | 22 |
| Same 24 historical starts | TT503, frozen | 118 | 4 | 0 | 18 |

Keep TT503 as a useful new starting point for learning. Keep TT487 deployed as the reference for retention. Across these 48 starts, opening failures fell from seven to three. The trained maps were frozen throughout both evaluations. This experiment shows what previous instruction transferred. It does not establish improvement from learning during a rally, complete retention, median 30, or a 100-return direct streak.

## What changed

The successful teaching controller combines an older direct motor map, a cheap learned readout of seven successive stereo estimates and arm encoders, and an expensive nominal search. Previously the direct pupil copied changes from both the temporal readout and search. TT503 executes the cheap readout itself and learns only the remaining change in the desired joint target. Up to five distinct local feedback maps estimate this change from the current public optical/body measurement. At every control tick the actor emits one signed joint increment. It neither saves a future stroke trajectory nor runs the teacher or its near-side search.

The five-clock update cadence and the optical conditions for a possible correction are inherited table-tennis scaffolding. The actor derives update age from its own public observations. It does not receive the teacher's actual choice, its acceptance decision, simulator contact, future flight, or the opponent's target. On all twelve archived teaching games, the current cheap controllers alone exactly reconstructed the desired targets on 92,937 of 117,026 control clocks. The remaining 24,089 potential correction clocks included the teacher's declined opportunities. The original 4,853 decision opportunities were reconstructed from the optical history.

For an ablation, the same restored motor readout used one correction map pooled over all five ages. On the original eight-start comparison its median was 4.5 against the incumbent's 2.5, with two immediate faults versus zero. That initial observation motivated an extension with unchanged weights to the remaining sixteen already assigned starts. There its median was 2 versus the incumbent's 3.5. Across all 24 the pooled policy scored 103, median 2, with four zeros. Treat that combined pooled comparison as exploratory because the extension was selected after the first eight.

On 5,793 identical public control frames, average single-thread CPU time per actor call fell from 0.287 to 0.175 ms, about 39%. The 95th percentile fell from 0.612 to 0.542 ms. These timings exclude native rendering, arm dynamics and the physical opponent. The incumbent reconstructed its recorded joint commands. The physical evaluations separately reproduced the known 12-return control point before and after assessment.

## Physical and retention evidence

Fresh compact return totals increased from 53 to 80, while lateral totals fell from 46 to 40. Twenty-two of 24 terminal arm faults included an actual near touch under each controller. TT503 had 14 own-half endings, so reaching the ball continues to be an insufficient training objective. On release 3379, independent signed-command replay verified both the incumbent's 10 and the new arm's uninterrupted 23 answered returns with clear geometry. The film reconstructs the same initial shot and every native event and placement.

The historical roster was separate from training. The retention check was sealed during the fresh assessment, before its final score was known. The age-conditioned arm qualified by raising the fresh median without adding immediate faults. On the old roster it lengthened 13, shortened nine and tied two. It rescued all four original zeros, which became 1, 2, 4 and 6 returns. The opposing physical bounce and legal service have separate accounting from each earned arm return.

[Watch the 10-to-23 comparison](independent-pair.mp4) · [Independent court audit and clearance](independent-verification.md) · [24 fresh scores](results.json) · [24 retention scores](retention/results.json) · [Reissued historical rescue and regression](retention/native-pairs.json) · [Control cost](control-cost.json) · [Registered protocol](protocol.json)
