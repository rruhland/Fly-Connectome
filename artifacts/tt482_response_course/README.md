# TT482 — protect good strokes while training a continuous motor response

TT482's learned direct controller scored **40** legal returns on 24 fresh TT478 streaks against **37** for the original. The median stayed at **one**. It turned one exactly matched missed opening into four consecutive answered returns, but shortened three other streaks and reduced the number reaching five. The original remains the default. The physically verified rescue and a separate 3→9 extension show what was acquired, not that typical performance has improved reliably.

TT470 already tested orthogonal perturbations of a direct per-joint feedback matrix against full legal returns. TT432 already optimized an expressive motor map against successive physical returns. Neither improved typical fresh play. TT482 changes the coordinates explored, not just the number of trials or the reward. It fits how paired real actions actually moved the arm, then favors directions that can change those public states where the incumbent failed while making smaller predicted changes where it already paid. Once those directions are fixed, only actual complete native points decide whether a motor update moves forward. There is no runtime selector, planner, commanded stroke tape or backpropagation.

## Measured actuation and protection

The first stage learned a small recursive lag model from 80 actual signed action sequences across 44 releases. The branches shared all signed controls and actual state until the public cue. This historical stage reads only the issued commands and actual joint encoders. All actions from a release are held out together. Relative to a zero-effect estimate, four-clock RMS endpoint error fell from 9.37 to 7.28 mrad, with 48 of 52 material joint differences facing the predicted way. At seven clocks it fell from 28.86 to 19.54 mrad with 143 of 152 signed differences correct. These are predicted attained body responses conditioned on the actions that actually occurred, not predicted legal strokes.

In the native qualified TT478 court, a new set of complete unchanged points supplied causal camera/encoder windows on genuine legal receipts and actual arm faults. A ridge inverse maps the learned achievable body rate through the optically calibrated blade Jacobian. Maximizing failed-window sensitivity relative to paid-window sensitivity produces three continuous current-state feedback directions. The nominal controller, physical plant and joint rails are unchanged. At the preissued-action preflight the three directions have RMS signed magnitudes of .182–.210 on failed windows versus .094–.122 on paid windows. This is soft protection, not a guarantee of unchanged touchdowns or preserved rallies.

Six signed coordinate alternatives per generation play full points on actual measured starts with identical seeds across roles. Each takes the current frozen successful checkpoint into the next earned experiment. The first legal six strokes carry full training weight, with smaller positive weight for the next four. A real winning return without a far reply still receives the same legal credit. Small caps avoid optimizing a single long outlier. The score contains no geometry or desired movement label. To reduce entanglement with one opponent lottery, a real opening is also replayed with a separately assigned sequence of future original-law draws. The same opening alone does not guarantee the same count. The frozen base made two versus one, and three versus two, on two such matched initial states. A new candidate can advance only with gain and median/zero retention on eight complete development points outside optimization selection.

The two cold failed openings that landed in the optimization roster, 15506 and 3346, were both touched before training and by all six signed alternatives. Their actual flight changed substantially nonetheless. Forward departure swept −2.63 to +2.16 m/s on 15506 and −1.82 to +3.32 m/s on 3346, without a legal near return on either. Native separation is read here only to diagnose what the observed commands did. The problem on these starts was not an inactive actuator and a later-draw resample cannot solve an opening that never paid.

Both hardware and legal powered opponent remain unchanged. The protected baseline frames, physical training trials, development games, any unopened or completed fresh assessment and actual referee outcomes remain directly auditable in the artifacts. No selection occurs on the fresh roster. If a learned checkpoint advances, the separately assigned fresh streams carry legitimate wins into their next normal serve and end at their first actual playable arm fault.

## Actual whole-point training

| Checkpoint trial | Current → proposed practice returns | Separate development legal returns | Median / zero developments | Carried? |
| --- | ---: | ---: | ---: | --- |
| Original | — | 10 | 0.5 / 4 | Starting point |
| G1 | 5 → 8 | 11 | 0.5 / 4 | Yes |
| G2 | 12 → 18 | 9 | 0 / 5 | No |
| G3 | 11 → 16 | 14 | 0.5 / 4 | Yes |

All 100 optimization plays reached actual point awards, including 90 signed alternatives and 10 replayed carried-center points. Ninety-five issued a signed change above 0.1 on at least one joint. Every tested opening had unchanged prior controls and an identical actual receipt against its nominal comparison. None of the two distinct cold missed practice openings became legal in the signed alternatives. Among all other alternatives only one paid opening was spoiled, on 11218 by a nonselected direction. Positive outcome changes within training predominantly came after a valid opening, not from inventing unobserved targets. The three optimizer batches took 497 CPU seconds and 24 validation points took 87, beyond 128 CPU seconds for the original control plays. The frozen twice-updated checkpoint kept an exact paid and answered development rescue on 9970, and raised 3522 from three to seven legal returns while keeping its opening paid. It lost the originally paid opening on 8322. This is not flawless retention.

## Independent complete streaks

| Native outcome on 24 new assigned starts | Original | Learned |
| --- | ---: | ---: |
| Completed without censoring | 24 | 24 |
| Legal own returns | 37 | 40 |
| Those returns answered by TT478 | 37 | 40 |
| Median returns | 1 | 1 |
| Playable starts with zero own returns | 11 | 10 |
| Streaks reaching ≥5 / ≥10 | 3 / 0 | 2 / 0 |
| Legal openings from identical actual feeds | 13 | 14 |
| Compact total / median | 28 / 1.5 | 27 / 1.5 |
| Lateral total / median | 9 / 0.5 | 13 / 1 |

Every stream started with a real playable opening and ended on an actual arm fault. None needed a neutral re-serve or had a winning return to carry into a new point. The carry rule was enabled but not exercised in this particular panel. Four scores rose, three fell and 17 tied. The paired mean change was +0.125 returns with a bootstrap interval of [−0.667, +0.917]. The real lateral change is descriptive for twelve starts and does not establish broader reliability. Removing the single largest gain would make the total change −3. The original exact opening paid on 13 starts and none was lost. Ten exact shared missed openings stayed missed.

The two physical gains are different. On **7842** both roles touched the exact same opening ball. The original went long, whereas the learned action landed legally and received a physical reply. Its initial forward/up departure changed from 4.16/3.84 to 4.27/4.11 m/s. The learned arm then made and received an answer to four consecutive legal returns in 8.36 s. On **12850** both roles paid and drew a reply on the exact same opening. The first changed strike induced a different second arrival, with measured receiving height changing from 1.019 m to 1.032 m at the same depth and incoming upward speed from 1.40 to 1.11 m/s. The point extended from three to nine answered returns over 15.81 s, with **no proven fix of a shared missed later ball**. Action-only replays under the same TT478 opponent reproduced every event and placement on both pairs. Across 16,034 CAD/native samples including terminal states there were no penetrations and the closest clearance was 15.19 mm. The full signed tapes and these separate witnesses are retained.

The important distinction is between learning some useful new actions and learning where they are reliable. We now have a real opening rescue beyond the optimization and a real continuation gain, plus a physically useful identified actuator response. The unchanged median and remaining ten failures show that global use of these three dimensions did not solve the consistent opening problem. Keep the incumbent and the acquired motor option for future evaluation, not a new threshold or unbounded coordinate sweep.

## Reproduce

Run with the project native Python and single-thread BLAS. The controlled practice, optimization and later assessment record per-run state and resume without repeating completed points.

```sh
python -m scripts.experimental.tt482_measured_actuation
python -m scripts.experimental.tt482_response_course seal
python -m scripts.experimental.tt482_response_search seal
python -m scripts.experimental.tt482_response_course controls --cores 4
python -m scripts.experimental.tt482_response_search train --cores 4
python -m scripts.experimental.tt482_response_search held --cores 4
python -m scripts.experimental.tt482_response_audit
python -m scripts.experimental.tt482_response_audit --held
python -m scripts.experimental.tt482_response_witness --id 12850 --core 4
python -m scripts.experimental.tt482_response_witness --id 7842 --core 4
python -m pytest -q tests/test_tt482_response_course.py
```
