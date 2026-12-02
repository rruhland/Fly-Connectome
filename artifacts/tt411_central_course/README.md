# TT411 — a longer central course with gradual withdrawal

**Forty-eight additional coached practice points did not make ten returns ordinary.** On 24 independent central starts, with no teacher during assessment, the median rose from 1 to 1.5. The final pupil returned 54 of 74 legal opponent deliveries, compared with 50 of 71 at entrance. Neither policy reached ten. There were 12 longer points, seven shorter and five unchanged. The mean paired change was +0.17 returns per point and the release-bootstrap 95% interval was −1.08 to +1.33. Do not treat this as a reliability improvement or use more of the same course as the next experiment. [Every assigned game, arrival and terminal outcome](results.json)

| 24 actual points each | TT408 entrance | After TT411 |
|---|---:|---:|
| Legal near returns / actual legal far deliveries | 50/71 | 54/74 |
| Legal returns with a powered answer | 47 | 50 |
| Legal openings / delivered | 17/24 | 16/24 |
| Legal later returns / delivered | 33/47 | 38/50 |
| Median own returns | 1 | 1.5 |
| None / at least 5 / at least 10 / at least 15 | 7 / 4 / 0 / 0 | 8 / 5 / 0 / 0 |
| Longest own rally | 8 | 7 |
| Near terminal touch fault / untouched | 19 / 2 | 19 / 1 |
| Eligible far failures ending the point | 3 | 4 |

All 48 assessment points ended by the native referee. Both roles had all 24 physical opening deliveries, with 14 and 15 later no-legal-feed requests retained separately from far delivery faults. Actual incoming centers at depth −1.10 m range from x −.140 to +.171 m and z .937 to 1.083 m at entrance and x −.138 to +.116 m and z .913 to 1.079 m after training. This is a bounded, stochastic central benchmark, not wide-table play. The 24 opening arrivals match exactly across both roles. The final pupil newly paid and drew a powered reply on 15406 and 5610, and lost three previously answered originals (14606, 8622, 3866). On 12138 the opening legally paid before and after, but only the second drew a powered answer. No later receipt retained exact incoming identity across the two roles. Later totals measure complete play after physically divergent actions, not five proved identical-ball saves. [Entrance game tapes](held-entry.json.gz) · [Final game tapes](held-final.json.gz)

The remaining bottleneck is **turning contact into a legal departure**. Nineteen of twenty final missed deliveries touched the ball, including twelve later ones. Fourteen of those nineteen ended in an own-half bounce, four with prior net contact. Median forward/upward native separation speeds were 3.44/1.19 m/s for final touch faults versus 3.84/2.45 m/s for final legal returns. This identifies the failure at departure, not its unique cause. The archived evidence does not separate contradictory local command labels from inadequate motion or phase information. One complementary question is whether changing only the feedback-controlled recovery after visible departure can improve the next receive without altering an already-working initial stroke. TT411 retrained only inbound commands and kept earlier recovery unchanged. [Native separation events by receipt](results.json)

## Course and controls

TT408 showed a 22-return direct rally and improved later play, but one long point did not make ten returns ordinary. TT411 used 48 real measured practice starts in four chronological 12-point blocks and one separate 24-start paired frozen assessment. The actually attained TT408 endpoint was the entrance checkpoint. The arm, fixed clamp, original sensors, control clock, referee and central stochastic powered opponent were unchanged. No whole-game data were picked by outcome. [Frozen assignments](protocol.json) · [TT408 entrance](../tt408_central_accrual/README.md)

The teacher can physically take over at the same observed inward depth as earlier work. It acts from the pupil's true reached state, continues the actual ball and hands back after visible departure. Training invitation probabilities use only the current camera/encoder support distance and a local frequency of failures on earlier **unassisted, legally delivered** balls. They never read the current ball's future outcome. No point is stopped when its three allowed coaching windows expire. A coach imitation packet needs a changed signed control before actual contact plus a legal landing and powered far answer. A small number of successful pupil-only samples also enter the memory, at most one opening and one later engaged motion per game and at every third eligible pre-turn clock. This is rehearsal of a self-earned action, not proof that the policy discovered a new action in that window.

The policy retains all original corrections in the common signed output frame and accrues windows at each completed 12-point boundary. The exact resulting pupil acts on the next twelve. The assisted course earned 208 of 250 real deliveries, with 76 physically changed, paid and answered tutor packets and 132 legal returns without a takeover. Those unassisted actions occurred inside coached games and are not a separate unassisted benchmark. The four updates kept every original row and added 395, 319, 194 and 352 actual command labels. The final bank has 1,763 rows. [Final parameters](practice-4-model.npz) · [Training ledger](results.json)

Deployment uses the same TT404 optical/encoder-to-one-delta readout. No teacher, candidate simulation, trajectory queue, risk scheduler or goal label runs in the held near arm. The stock teacher uses its original nominal planner only while it physically issues training commands. The far paddle runs its own independent search and native legal referee throughout. [Search-free deployed model origin](../tt404_center_handoff/README.md)
