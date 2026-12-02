# Does early tracking improve a complete game on a fresh launch?

Moving earlier rescued one independently assigned opening. On release 4083 the ordinary arm touched the ball and faulted. With a small, bounded joint correction toward the approaching ball, it made ten consecutive legal returns against the reactive opponent. Adding examples of successful strikes to guide that same early movement missed this opening. Across the sixteen assigned starts, the ordinary arm still gave the strongest typical game.

| Frozen arm on the same 16 starts | Returned / received | Median rally | Games reaching 5 | Games reaching 15 | Longest |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary control | 91 / 106 | 4.5 | 8 | 2 | 21 |
| Early motion using learned strike effects | 67 / 82 | 2.5 | 7 | 0 | 11 |
| Early motion using object tracking alone | 81 / 96 | 2.5 | 5 | 2 | 21 |

All three played the same fifteen actual opening flights. On the sixteenth assignment, 4000, the far opponent had a legal feed and failed to deliver. Tracking alone gained the opening 4083 and lost the openings 14044 and 11066. It kept eleven other paid openings and missed 5787 in common with stock. Over full games it improved five, shortened eight and tied three. For example, games 7214 and 5766 grew from 9 to 19 and from 5 to 21. Games 12004 and 13281 fell from 17 to 4 and from 21 to 3. Each real legal stroke influences what the opponent can play next. The opening comparisons use an identical incoming ball. The complete-point totals include those subsequent changes in trajectory.

The early tracking controller received camera-based forecasts, joint feedback and arm kinematics. It used a previously earned ordinary motor bank and received no examples of strike effects in its added early component. These were frozen evaluations. The result supports earlier body motion as a means of rescuing particular balls and leaves open how the learner can choose when and how to employ it.

[Complete matched results and per-request delivery ledger](results.json) · [Launch assignments](protocol.json) · [Full tracking action tapes](feedback.json.gz) · [Ordinary and strike-conditioned controls](../../tt328_continuous_feedback/README.md)

## Replay and coverage

On 4083 the ten legal strokes occurred at five left, one center and four right paddle locations, spanning 0.70 m laterally. The action-only replay reproduced the game and found zero CAD interpenetration in 8,913 simulated substeps. All ten scored on the same paddle face. The stock replay reproduced its rim contact and fault. [Ten-return film](4083/tracking.mp4) · [Ordinary film on the identical opening](4083/stock.mp4) · [Per-contact positions](4083/tracking.json)

All 284 actual incoming balls across the three arms had positive physical location evidence. Stock had twelve untouched balls and three touched faults, early tracking had twelve and three, and strike-conditioned tracking had eleven and four. All three failed to deliver the eligible far opening on 4000. The tracking arm had two further requests with no eligible feed (11302 and 14044), and the strike-conditioned arm had one (5766). The full request ledger identifies each case. [Reach witnesses and opponent failures](reach/results.json)

![Reachable-area evidence and complete-game survival](reach/pooled-stock.png)

Combining these sixteen stock games with the previous 28 yielded 44 distinct measured starts with the same frozen bank, optical calibration and clamp pose. There were 293 legal arm returns on 332 incoming balls. The median was 4.5, 22 starts reached five, seven reached fifteen, and one reached thirty. Two eligible far deliveries failed. Every one of the 39 learner misses remains in the denominator.

Of 67 lateral-height cells backed by independent calibration, the arm made a return in 42. Nineteen had five or more distinct starts and at least 90% legal returns. Six had five or more starts and fell below that rate, seventeen were sampled by fewer than five starts, and 25 received no primary-location offer. A primary location is a timed crossing of the ball with a demonstrated reach patch or the measured contact. It is one location per incoming ball; a flight can traverse additional cells. Under the 1.00 m primary-height cutoff the arm missed 19 of 43 balls. Above it, it missed 20 of 289. Thirteen low misses were within 25 cm of the centerline. Eleven of those passed untouched. Of all nineteen low misses, sixteen occurred after the opening, including thirteen untouched balls. This pool contains no primary low-left offers. All thirteen calibrated cells at or above 1.25 m likewise lacked a primary offer. Independent scans can establish other crossings of the same flights; those crossings are distinct from their primary locations. The finer depth-aware witnesses and all outgoing-dependent flight histories remain available. [Pooled grid, releases and failures](reach/pooled-stock.json) · [Prior 28 starts](../../tt322_early_risk/README.md)
