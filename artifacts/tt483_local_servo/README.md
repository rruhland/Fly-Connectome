# Learning joint commands from longer demonstrations

The pupil uses a camera observation and its own encoders every control tick to find similar past states. It combines the joint rates actually issued in those states with feedback on its current servo reference. The learner stores individual state/action observations with no sequence index. At evaluation the teacher is absent. The physical opponent is the qualified TT478.

After one teaching point (4,701 clocks), this policy made three returns across 12 separate assigned starts. After adding three further lessons (45,497 total clocks), it made 13. Five of the 12 points improved, seven tied and none shortened between these checkpoints. The capable existing direct controller on the same twelve starts still scored 56. All three roles encountered one unplayable opening. Independent native event counts reproduced each score. Eleven opening records were identical to the bit; the twelfth had the same landing location and sub-1e-9 differences in spin, velocity and position.

| On 12 held ordinary points | One lesson | Four lessons | Incumbent direct controller |
|---|---:|---:|---:|
| Legal / physically answered | 3 / 3 | 13 / 13 | 56 / 56 |
| Median | 0 | 0 | 2.5 |
| Zero returns, including the unplayed start | 10 | 7 | 4 |
| Compact / lateral legal returns | 3 / 0 | 12 / 1 | 37 / 19 |

As a check on what more teaching bought, 8524 went from zero to six after its lesson was included. The earlier trained 11820 stayed at four. Both are practiced starts. On two other previously unseen **teacher** points the additional experience reduced command error even when the pupil was given the expert's exact sensory and body history. On the 45-return lateral point the carried pupil issued the opposite sign on 27% of materially active axes in the final ten clocks before physical contact, compared with 10% outside the preceding 28-clock approach. On the 190-return compact point the corresponding rates were 19% and 8%. For this audit a materially active axis had absolute demonstrated normalized command above 0.2. The contact timings are an analysis label. This locates an error in the controller even before its own earlier commands can alter the incoming state.

The learner took about 0.30 ms per 60 Hz control tick with four lessons. These are frozen post-coaching point evaluations. Practice used previously collected full planner demonstrations; it has not shown autonomous learning of a high median. [Sealed inputs and starts](protocol.json) · [All arm scores and opening matches](results.json) · [Actual held teacher command error](held-command-errors.json)
