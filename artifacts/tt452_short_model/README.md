# TT452 · Learn short sensorimotor rollouts, then put the correction on court

The earlier body forecaster TT344 could approach a *supplied* encoder target, and the TT446 footprint controller frequently changed the arm without helping whole points. TT452 learns what a currently feasible **different continuous action** does to the camera/encoder relationship several clocks later. Physical learning can then retain or reject that model-suggested change on real legal returns with genuine powered replies. The model is never allowed to declare a synthetic return earned.

## What the learner sees

- Actual stereo position and velocity, encoder pose and short encoder differences, earlier issued normalized joint commands and own reference. Training uses successful and failed measured transitions, including previously untouched balls. The only ball-outcome labels are official legal awards, subsequent legal powered replies and visible flight. The arm's blade coordinates come from an existing public optical-marker calibration. No true simulator body pose, ball, contact time or opponent intent enters a fit or the executing policy.
- A learned input-dependent one-clock encoder response can roll body state forward under feasible candidate actions. Short optical prediction learns the observed increments beyond the camera packet's original constant-velocity prediction. A separate readout estimates expected return and powered reply from the reached relative blade-frame pose and rates, retaining actual paid and failed outcomes. Every split holds out the whole measured release and all of its actual alternatives.
- Offline optimization at early cues independently draws five continuous motor rates at two knot points and changes them jointly. It scores only the 5- and 8-clock predicted sensorimotor results using the learned readout, penalizes motor effort and poor support, and refuses weak motions. The old physically issued actions at those training states are a common nominal control sequence only *in the offline optimizer*. The optimized rate corrections and zero on prior earned states form a small current-observation field. In the actual game the field never receives an archived control sequence or runs the predictive model, search or any near teacher. The original earned TT444 player still supplies the base feedback and earns all referee outcomes normally.
- The practice panel pairs this one distilled learner and the unchanged acquired TT444 on six independent actual compact TT444 points and six under the existing wider TT409 lateral opponent. All points are full and adjudicated. The fixed second panel is reserved for a once-refit direct readout only if practice independently demonstrates two new exact powered returns, one is under the wider law, exact paid outcomes do not regress in aggregate and the typical point does not shorten. A later ball counts as exactly shared only when its measured strike and actual prior signed command prefix are identical.

## Predictive gate before new play

The body fit used 11,067 moving transitions from 40 source releases. At five native control clocks, the physically disjoint factual test gave median joint RMS error .027 rad versus .124 with continued encoder rate, and optical RMS error 6.5 mm versus 21.0 with continued packet velocity. At eight clocks the corresponding results were .035 versus .221 rad, and 13.0 versus 53.5 mm. These are measured factual inward segments with the original issued controls, not absent-contact or across-impact prediction.

In a stricter test of action response across nine source-disjoint physically probed releases, the model reproduced all 16 material lateral motion signs among 28 actual comparisons. Three-axis blade displacement RMS was 7.1 versus 13.1 mm on the validation split and 4.8 versus 6.1 mm on the audit split (zero change is the comparison). The model chose the actually powered branch correctly on four of six nontrivial powered flips, while the value readout supplied with the actual earned future encoder and camera reached state chose five of six. Both are very small samples. They meet the minimum to try real controls, not to claim dependable payoff prediction.

The continuous offline optimizer distilled 32 proposals across 27 source releases, six at measured lateral offsets over 17 cm. These are model outputs only. Each physically different issued command and actual return outcome remains separately logged.

[Sealed model and source splits](fit-protocol.json) · [Factual and signed model audit](forecast.json) · [Optimized training proposals](distill.json) · [Prospective physical course](protocol.json)

## Actual practice and fresh points

The model-generated direct readout passed its preregistered physical practice gate. The native opponent delivered all 12 openings. On the same actual incoming ball and unchanged signed prefix, it repaired two previously touched faults and both acquired real powered replies. `6050` under the wider law went 0→6, with actual first contact at lateral x≈−.293 m. `15266` went 0→9, with first contact at x≈−.268 m. No exact earlier paid receipt was lost. These are improvements to the outgoing shot, **not** newly established reachable coverage. The first intervention clock was at public y≈−.765 and −.795 m, respectively. The reached blade moved about 16 and 18 mm left by eight clocks, measured using the same optical body calibration. On `6050`, isolated native verification also shows the actual outgoing vertical separation speed change from −1.58 to +3.13 m/s. No native separation speed entered any learner.

| Full physical points | Frozen acquired TT444 | Distilled/direct correction |
| --- | ---: | ---: |
| Practice legal and powered | 21 | 42 |
| Practice median / zero points | 0.5 / 6 of 12 | 3 / 4 of 12 |
| Wider practice legal and powered | 5 | 16 |
| Independent held legal and powered | 34 | 30 |
| Independent held median / zero points | 1 / 7 of 16 | 0.5 / 8 of 16 |
| Independent held points with ≥5 / ≥10 | 2 / 2 | 1 / 1 |
| Wider held legal and powered / median | 6 / 0.5 | 7 / 0 |
| Compact held legal and powered / median | 28 / 1.5 | 23 / 2 |

The **practice-adjusted** direct readout used 37 contemporaneous observations from the 12 practice starts to calibrate local correction amplitude against actual matched powered-pay changes. It played the 16 new full points once, along with its frozen acquired reference. It changed 44 delivered receipts in these points, including six with an initial measured lateral offset over 18 cm, but it **did not add any exact held paid return or new matched touch**. There were 15 identical opening deliveries: eight stayed paid with powered replies, six stayed unpaid, and `14258` changed from powered to a touched fault. One wider point had no delivered opening in either role. A longer held point such as `10034` (1→11) is a real rally gain, not a newly repaired identical later ball. Two whole points improved, three worsened and eleven tied. The matched mean change was −.25 legal returns, with resampling interval −2.06 to +1.63.

The baseline had 49 actual deliveries, 12 touched faults and 3 untouched. The alternative had 45 actual deliveries, 10 touched faults and 5 untouched. No eligible far delivery failed in either role. Requests lacking a feed opportunity were 12 and 11 respectively. Across held wider games the right/left separation counts at actual contact x greater than +.20/below −.20 m were 2/2 touches before and 3/1 after, with 1/1 paid both before and after. This is no reliable widening. In sealed release order the respective complete totals were `[0,0,0,12,2,2,0,2,0,1,1,1,0,0,11,2]` and `[0,0,0,4,0,2,0,2,0,4,1,11,0,0,4,2]`. The in-game totals were 85.52 and 77.87 seconds. Measured CPU was 1.45 seconds for fitting/audit, 2.67 for distilling, 142.80 for all practice, and 166.20 for the matched held games.

## What to retain

Keep the **measured short motion predictor**, not this powered-value controller. An independent read-only stricter replay starts all alternatives on the *same measured camera, encoder and reference before the first different issued command*. It keeps 62 physically matched branch comparisons from 10 disjoint older releases. With 5 and 8 clocks, material lateral direction predictions agreed 18/18 and 29/30, and displacement error was 4.2/7.8 mm versus a no-effect model's 6.0/13.0 mm. However, at the same horizons the rolled value head preferred the actual powered return in only 5/14 and 4/10 flipped cases where both endpoint optics were still inward. At eight clocks many decisive physical episodes have already ended or become optically unobserved, and this partial denominator is explicit. The original aggregate gate was too small to clear that distinction.

The failure is compatible with successful steering into a plausible pose while the actual face velocity or flight narrowly faults. It does not imply the servo cannot issue meaningful new control. The learned value head's main defect is that a reached snapshot and a smoothed score estimated from it do not reliably predict which action produces a legitimate powered flight. The physical practice examples are valid donations to future training. The correction was not promoted, and neither threshold nor action was retuned on this held cohort.

[Physically matched practice](practice-physical.json.gz) · [Actual update and practice scores](earned.json) · [Every complete held point](held-physical.json.gz) · [Held grades](held-results.json) · [Same public initial-state response audit](common-origin.json)

## Replay

With the project's normal single-thread headless MuJoCo runner, run `python -m scripts.experimental.tt452_short_model fit`, then `python -m scripts.experimental.tt452_dyna_course distill`, `practice --cores 1 3`, `grade`, `held --cores 1 3`, and `held-grade`. The physical roles resume at complete saved point boundaries. `python -m scripts.experimental.tt452_common_origin` uses archived controls and public observations only and runs no new physics.
