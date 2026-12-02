# A 33 ms actuator delay on the clamped SO-101

Eight fresh, reachable-opponent launches tested the hypothesis that a direct joint policy transfers better when actuator timing changes. A FIFO delayed only the physical near arm’s commands by two 60 Hz control ticks. The learner continued to see current camera observations, encoders and its own issued commands. It received no delay value. Every delayed game recorded the applied commands and verified the exact shift against every issued tick. The powered opponent and the ball physics were unchanged.

| Frozen learner | Legal returns, nominal / delayed | Longest point, nominal / delayed | Points reaching five, nominal / delayed |
| --- | ---: | ---: | ---: |
| Planner-assisted, ordinary six-game bank | 20 / 6 | 5 / 1 | 3 / 0 |
| Search-free, learned from executed planner motions | 3 / 5 | 1 / 2 | 0 / 0 |
| Search-free, with another 419 teacher labels on student-visited states | 5 / 5 | 3 / 3 | 0 / 0 |

All eight openings were delivered and verified identical through far contact, separation and near bounce in each paired comparison. Delay changed one formerly legal assisted opening into a miss. The first search-free policy gained one legal opening under delay, as did the corrected policy on a different launch. Later opponent returns depend on the receiver’s own movement. The direct policies start from weak nominal performance. Holding their totals steady establishes little about high-performing play or learning speed.

These scores measure immediate transfer with fixed parameters. The extra teacher labels were collected during a separate nominal practice course before this test. The direct actor uses a hand-selected lateral projection and depth-dependent features derived from the camera. General cross-task perception and online adaptation are open questions.

[All paired openings and scores](comparison.json) · [Nominal assisted games](../tt388_direct_transfer/held-baseline-mixed.summary.json) · [Delayed assisted games](held-assisted-lag2.summary.json) · [Nominal direct games](held-pupil-lag0.summary.json) · [Delayed direct games](held-pupil-lag2.summary.json) · [Corrected direct games under delay](held-corrected-lag2.summary.json)
