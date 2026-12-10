# Learning where to aim the retained direct movement

A low contact on the paddle was a useful clue about missed shots. It did not mean that aiming lower on every approach would teach a stronger policy. After 28 chronological practice streaks the learner selected its original aim.

## From observation to an actual control intervention

Across two previous 24-streak panels of the original arm, the contact was a median 11.6 mm below the racket origin on 227 legal returns, 34.1 mm below on 30 own-half faults and 47.8 mm below on eight floor faults. The nine long faults were a median 7.3 mm above center. The ranges overlap. These heights are native diagnostic measurements used to motivate the experiment. The policy learns exclusively from ordinary scores. [Source counts and distributions](results.json)

During each visibly inward approach, the arm queries its previously trained camera-to-joint field at the measured height, or 20 mm above or below it. All other camera readings, timing decisions and seven-frame motion estimates receive their original inputs. The downstream movement correction retains its own ordinary response to the newly requested joint reference. The extra calculation changes the coordinated movement the arm already knows, with no additional photos or predefined stroke. The zero-offset arm exactly reproduced all 418 original commands and every native event and placement in the disabled comparison. [Protocol](protocol.json) · [Unmodified reference](stock-parity.json)

Every practice streak uses the same real reactive TT478, measured serve and win-carry rule. Each approach gets one choice and one actual motor trajectory. The learner starts with equal priors, explores all three choices, and updates their legal-return rates at each point ending. Once each had five observed outcomes, half the choices exploited the current preferred setting and half explored uniformly. The estimator weights a reward by its recorded inverse choice probability. Adjacent choices within a point share the checkpoint available at that point's start. The first and later real receives are counted. Unanswered legal winners receive full credit. The acting arm receives only camera and joint data while acting; a separate audit matches the public score credit to the relevant physical receive.

| Queried height | Actual receives | Current legal | Of the following available balls, legal | Final weighted estimate of current pay |
|---|---:|---:|---:|---:|
| Original | 27 | 19 | 16/19 | .757 |
| 20 mm lower | 39 | 29 | 20/29 | .750 |
| 20 mm higher | 31 | 21 | 14/21 | .699 |

There were 69 legal returns in 97 offers. The following ball used the running policy, so the last outcome spans potentially different subsequent choices and incoming flights. The arms were randomized adaptively. The raw fractions and the stabilized estimates need not rank settings in the same order. All 28 practice starts were previously assigned to another experiment; these are new trajectories and new training rewards on familiar starting conditions. A single signed change is shared across the entire inbound query. No claim about context-dependent aiming follows. [Chronological checkpoint](checkpoint.json)

On three signed native reissues, changing the query materially changed the joint command on 146/163 lower-aim clocks and 158/183 higher-aim clocks. Both policies in this comparison received the same real body, reference and sensory inputs, with the alternate joint rate only measured in shadow. All original trajectories, events and placements reproduced exactly. The failure to choose another height is meaningful because the intervention did alter motion. The independent 24-start test stayed unopened under the registered rule. [Signed witness](signed-control-witness.json)

Reproduce in the research Python environment with EGL and single-thread BLAS, using `python -m scripts.experimental.tt548_aim_height practice --core 4`, `python -m scripts.experimental.tt548_height_report sentinel --core 3`, `python -m scripts.experimental.tt548_height_witness --core 3` and `python -m scripts.experimental.tt548_height_report report`.
