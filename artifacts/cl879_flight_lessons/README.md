# CL879 · Seeing how the rally ended helped diagnosis but cost two returns

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/flight_lessons.py) · [Audit](../../scripts/continual/flight_lessons_score.py) · [Results](results.json) · [Tests](../../tests/test_flight_lessons.py)

**Reject this decision rule.** With full public flight observations the learner identified 13 of 14 own-half faults across the two test panels. The 50-tick cutoff identified none correctly. In both cases one out was called short. Full observations also identified both end-line faults. Of the other 32 faults, 31 lacked two clear departing packets. No assumption of missed physical contact follows. The classifications use the public award and camera packets. Only the auditor sees the official reason. The window comparison here uses the same simple detector throughout, unlike the velocity estimator used in CL660.

Use 93 CL510 arrivals with paired practice actions from CL658. For each outcome class of the rolling movement, estimate the success probability of each alternative. Estimate class probabilities at a new cue by weighting past public cues with the CL404 distance scales. Accumulate the actual recorded default's public lessons in order after each prediction. Compare the resulting choices using [CL659](../cl659_mode_feedback/README.md)'s independent branches. The two panels start with separate copies of the same practice. Future arrivals are fixed. No alternative's hypothetical outcome enters subsequent learning.

| Prediction | CL488 legal / stable | CL523 legal / stable | Choices changed / 188 |
|---|---:|---:|---:|
| Recorded rolling default | 98 / 85 | 42 / 40 | 0 |
| Full flight | 96 / 85 | 42 / 40 | 6 |
| Binary outcome | 96 / 85 | 42 / 40 | 6 |
| First 50 ticks | 96 / 85 | 42 / 40 | 4 |
| Exchange short and unseen | 96 / 85 | 42 / 39 | 15 |
| Frozen practice | 96 / 85 | 42 / 39 | 16 |
| Given current outcome class after the fact | 101 / 87 | 46 / 43 | 48 |

Stable requires the original height and both ±1 mm perturbed heights. The full model lost two and rescued none. Even the retrospective diagnosis row uses the practice-derived readout, so it is an example of the value of hindsight rather than an absolute ceiling. Among 14 perceived short faults the 13 alternatives offered five nominal and three stable rescues. Among 31 unseen departures five nominal and three stable rescues existed. Learning to distinguish short returns alone leaves very limited control over the remaining faults.

Run `python -m scripts.continual.flight_lessons_score` with the saved CL658 and CL659 evidence. Scoring took 0.63 CPU s. The off-policy test concerns choices among existing direct movement branches. No new streaks.
