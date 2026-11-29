# Can the learned receiver retain and improve its game on unfamiliar launches?

The course contains 192 separate measured start recordings. Each appeared in neither the earlier training stream nor the 96-point course that produced the 67-return rally. The opponent reacts to each actual shot and draws fresh lateral position, depth, height and speed over the standard broad region. One copy enters with the final 96-point motor memory and continues updating after every successful return. Two assessment copies play the first 24 launches with weights frozen. [Ordered starts, exclusions and source checkpoints](course.json)

| First 24 new launches | Arm returns | Opponent returns | Median arm returns | Zero | Reached 5 | Reached 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before the 96 games, frozen | 153 | 176 | 3.5 | 2 | 10 | 2 |
| Before the 96 games, learning active | 142 | 165 | 3 | 4 | 9 | 4 |
| After the 96 games, frozen | 93 | 116 | 3 | 5 | 11 | 0 |
| After the 96 games, learning active | 158 | 181 | 5 | 3 | 13 | 3 |

Starting from exactly the same post-practice memory, online updates added 65 returns. The 95% release-bootstrap interval for the mean gain was +0.58 to +5.17 per game. Nine games improved and six shortened. On physically identical incoming deliveries, 31 were landed by both arms, three were missed by both and two were landed only by the updating arm. The older frozen checkpoint still made 60 more returns than the newer frozen checkpoint, with a paired interval of −5.79 to +0.38 for the newer checkpoint’s change. [All paired scores, threshold survival and matched balls](held-retention.json) · [Active checkpoint after game 24](live-24.npz)

Release 7776 shows learning carried between games. Both arms touched the same first incoming ball. The frozen copy returned it onto its own half and scored zero. By game 21 the active learner had acquired a different motor memory from the preceding 20 games. It returned that opening legally and played an eleven-return rally. Independent dynamics replays reproduced both scores, both actual random streams and all referee events, with zero CAD penetrations across 999 and 8,965 substeps respectively. [Frozen replay](prior-miss.json) · [Learning replay](learned-eleven.json) · [Issued joint commands](learned-eleven-tape.json.gz)

The older checkpoint made 11 fewer returns with updates enabled. The newer checkpoint made 65 more, a change of 3.17 legal returns per game in the benefit of updating. Fourteen releases had a larger benefit from updating after practice, five had a smaller benefit and five tied. Both active learners experienced the same 24 releases in order. Comparing them directly, the newer one improved on 13, shortened seven and tied four. Its net gain was 16 returns, with a paired interval of −2.50 to +3.79 per game. The paired interval for the change in update benefit was +0.96 to +5.50. These intervals resample releases from one realized learning history per condition. Independent practice histories are still needed to establish typical gains across courses. [Four-way comparison and scores for every release](plasticity.json) · [Older active learner’s full games](before-live.json.gz)

## All 192 carried games

The arm made 1,029 legal returns and the physically reacting opponent made 1,207. Median rally length was three arm returns, with 53 zeroes, 79 games reaching five, 23 reaching 15 and a maximum of 31. In order, the eight blocks of 24 games gave 158, 133, 129, 109, 175, 131, 88 and 106 returns. Each block uses fresh releases, so this sequence alone cannot isolate a learning effect. All 192 games reached a referee terminal event. Two ended with an opponent loss. [Every referee event, goal and issued joint command](live.json.gz) · [Results by block](full-results.json)

Of the arrivals with a measured receive-line crossing, low-central balls accounted for 56 losses, 46 without racket contact. The arm returned 43 of 113 low wings, 355 of 397 higher central shots and 631 of 641 higher wings. The complete control loops used 2,799 CPU seconds for 1,940 simulated seconds, averaging 24.0 ms per command against a 16.7 ms control period. The simulator can pause for computation.

We independently reconstructed the motor bank before and after **every** game from its 12-game snapshots. The run earned 4,477 new camera-and-joint fragments. Motor serial advanced from 201 to 393 and retained its bounded capacity of 768. This verifies continuous learning state throughout the course. The held experiment measures whether these updates improved the resulting learner. [All checkpoint fingerprints and terminal causes](carry-integrity.json) · [Final motor memory](live.npz) · [Independent transfer protocol](../tt123_continual_transfer/protocol.json)
