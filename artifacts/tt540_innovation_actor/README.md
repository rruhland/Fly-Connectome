# TT540 · Learn a direct motor response to genuinely new visual evidence

**Do not promote.** The outcome-trained actor repaired an independently assigned opening and raised the median over eight fresh complete streaks, but did not beat the same architecture trained on rotated outcomes. Its 25 total returns also fell short of unchanged shutter's 26.

The arm learns a continuous correction to TT503 on one actual practice stream per assigned launch. Stock, learned and outcome-blind controls all use the same fixed TT537 real camera shutter and tracker. A changed observation schedule is not the treatment. There is no near planning or teacher, no native simulator state or event clock inside the player, no restored training trials, and no backpropagation.

## Actual practice and transfer

Twelve practice streaks comprised 13 ordinary points and 70 real legal returns. All 44 randomized windows settled. The zero, transverse +/− and upward +/− assignments had 6, 10/12 and 11/5 observed windows respectively. For the single outcome-linked update 37 actual paid stock observations supplied retention constraints. The one practice no-feed did not teach the actor. The outcome-blind fit rotated all credit across release boundaries. Neither fit received credit for any unissued movement.

| Eight fresh paired full streaks | Shutter TT503 | Outcome-learned | Outcome-blind |
| --- | ---: | ---: | ---: |
| Legal returns | 26 | 25 | 40 |
| Median | 2 | 3 | 5.5 |
| Paid openings out of 7 playable | 4 | 5 | 5 |
| Paid second returns | 4 | 4 | 5 |
| Compact / lateral total, 4 starts each | 18 / 8 | 10 / 15 | 28 / 12 |
| Zero streaks including one unavailable feed | 3 | 2 | 2 |

All initial received balls matched physically. Learning repaired opening 4263, 0→3, and lost none of four stock paid openings. The outcome-blind actor repaired a different one, 13095, 0→12, and likewise lost none. Three learned streaks rose, three fell and two tied. The fresh sample does not establish a width-specific gain. On four archived paid first points, remeasured with the exact same shutter, stock/learned scored 7→7, 2→5, 7→3 and 2→11. Every old opening stayed legal, but one subsequent trajectory shortened.

On fresh 5383 the learned arm's first amendment peaked at only .01362 normalized joint rate. Its opening still paid with an actual answer, but the resulting second receipt faulted with **no corrective amendment on it**, reducing the whole score from nine to one. A bound on correction norm is not a bound on subsequent physical behavior. The blind first amendments were larger in this panel, with median first-correction peaks .02618 versus .01815 for the outcome-linked learner. This is an architecture- and acquisition-matched blind control, not dose or trajectory matching after the arm diverges. No difference in camera schedule was assigned. Actually realized odd render counts can differ because the movements created different subsequent flights and point lengths.

All 44 training decisions had a preceding accepted exposure exactly one control earlier. The gap coefficient was unidentifiable and remained zero. The learned law responds to genuine visual innovations, but the experiment does not establish a benefit from learning across exposure gaps or independently validate the exponential response timing. Recorded native execution consumed 438.1 CPU seconds. No new tuning or larger roster was opened.

## Why change the actor

Original TT503's five age heads encode elapsed time since an inherited teacher decision opportunity. They do not tell the controller whether its estimator has actually seen new RGB data. `tt37_joint_capture.observed` presents six advanced p/v fields, and `tt483_local_servo.Sensor` resets its age on every finite packet, including propagated ones. The seven-packet cheap motor field also treats those packets equally. In TT536's eight fixed signed tapes, switching from propagation to actual fresh visual evidence changes the largest candidate joint rate by a median .442 on 12 odd immediately post-bounce clocks, versus .048 elsewhere among 153 odd inbound clocks. It corrects eight wrong vertical-velocity signs in the 12. All eight live point pairs nevertheless start changing actions *before* their first near bounce. That evidence motivates awareness of precise exposures and preparation, not an inference that a single bounce correction caused the live six-return recovery.

TT506's onset memory started at the teacher-opportunity timing, TT496 compared past sequences, and TT38 changed a planner's polling frequency. TT537 and TT538 are changes to the optical input rather than to how the actor learns to respond to that evidence. TT540 keeps those inputs fixed across the test roles. It also avoids appending action targets indiscriminately as in TT507. Its regression target is actual scalar legal credit under the real issued controls.

## Policy and training update

On a new accepted exposure the player compares current public p/v to a one-interval propagation of the previous accepted public observation. It uses bounded innovations in transverse position/velocity, vertical position/velocity and closing velocity, the elapsed time between true accepted samples, servo reference lag and actual encoder rate. A propagated packet does not create a new innovation. For a short response window the player fades the innovation's effect while repeatedly recomputing the motor command from current stereo and encoders. It does not retrieve or queue a movement. The motor response has two independent five-joint directions computed from a damped local Jacobian of the existing RGB-calibrated paddle map. They request transverse or vertical motion without intentionally rotating the paddle. Commands keep the ordinary rate and joint rails. The zero-vector default preserves TT503 including its actual reference accumulation.

Only one physical command is applied at each clock. On alternating eligible visually observed receipts, practice samples zero or one of the two positive/negative coherent responses uniformly. The other receipt receives unchanged TT503. The actor reads the same observed flight to rearm in all roles. The audit attaches one full point for every legally scored current return, even an unanswered winner, plus one for a genuinely delivered and legally returned next ball. Missing feeds, unresolved attempts and overlapping labels are recorded and not imputed as real outcomes. The training player never receives private contact or score timing as a movement trigger. Native receipt facts are used only by the retrospective scoring audit.

The one update fits an immediate-context intercept plus the interactions of each randomized signed action with actual camera/body features by regularized least squares. Whole practice streams are equal-weighted. The two action coefficients become gains on the same bounded **current** motor corrections at deployment. Gains are jointly shrunken to keep a .45 summed normalized gain bound on observed paid stock contexts. This is a training-output constraint, not a guarantee of native retention. The outcome-blind fit uses the same physically tried actions, cameras, contexts, normalization and constraint, but rotates the complete settled credit away from its originating windows. There is no parameter search after inspecting scores.

## Enrollment and reproduction

The sealed launches include twelve chronological practice streaks and eight different held complete streaks. Nominal and reserve fingerprints are disjoint by split. Win carries enter entirely separate continuation decks across those splits. Four older paid TT536 points are a separate retention check under the same shutter. They are not independent new releases. Before the first point was saved, the initial proposed reserve was partitioned into the two disjoint decks without changing any assigned initial cards or inspecting scores. Complete native actor comparisons are the decision. No one receives a score until a real legal landing. The update and all exploration commands are preserved.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
python -m scripts.experimental.tt540_innovation_actor seal
python -m scripts.experimental.tt540_innovation_actor course --core 2
python -m scripts.experimental.tt540_outcome_audit
python -m pytest -q tests/test_tt540_innovation_actor.py
```

The actual assessment borrowed core 4 for previously unopened held rows 18–19, with a supervisor preventing overlap and allowing core 2 to verify those already-complete stored tapes before continuing to retention. A sequential reissue uses the same frozen protocol and assignments. [Native held and retention totals](results.json) · [Matched incoming and actual amendment audit](outcome-audit.json) · [Outcome update and blind control](model.json)
