# CL309 · Whole-movement velocity feedback replicated

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/arrival_feedback.py) · [Trials](../../scripts/continual/arrival_repeat.py) · [Audit](../../scripts/continual/arrival_repeat_score.py) · [Results](results.json)

On the remaining 28 launches the arm controlled every command from the first camera cue. One assigned wrist attachment per launch and two target requests, with the same earlier contact practice and attachment history as CL307. The clock, posture and velocity goal depend on that practice. Camera forecast held at the initial cue. These are paired development shots, not streaks.

| Motor | Contacts | Legal | Targets / 56 | Both / 28 | Targets by group |
|---|---:|---:|---:|---:|---|
| Fixed lag, primary | 48 | 39 | 33 | 14 | 16, 8, 9 |
| Lag from joint feedback | 43 | 40 | 37 | 17 | 17, 11, 9 |
| Joint feedback, zero requested speed | 48 | 3 | 1 | 0 | 0, 1, 0 |
| Earlier assisted teacher | 48 | 43 | 39 | 17 | 17, 10, 12 |

Both feedback variants passed the prespecified movement screen. Relative to the [CL307 student](../cl307_motion_student/README.md) fixed saved 17 and displaced two targets. Within-motion adaptation saved 21 and displaced two. Compared with fixed it saved four and displaced zero targets, winning three legal returns and losing two. The [pilot](../cl308_arrival_feedback/README.md) went the other way. No replicated benefit for inferring lag and no carry across launches. For the next study freeze lag to isolate persistent optical updates.

Worker CPU 173.74 seconds. Of 1,726 calls each, fixed peaked at 2.97 ms and online at 38.13 ms. Two online calls exceeded 16.67 ms under load. The p99 values were 0.13 and 1.80 ms. Cue preparation peaked at 14.62 ms. These are separate host times. Every accessed native encoder row and command was reissued. To regenerate in a scratch checkout under CL161 settings run each slot 0–3 of `python -m scripts.continual.arrival_repeat SLOT`. Audit with `python -m scripts.continual.arrival_repeat_score`.
