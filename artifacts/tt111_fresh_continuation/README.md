# Can the learned receiver retain and improve its game on unfamiliar launches?

The course contains 192 separate measured start recordings. Each appeared in neither the earlier training stream nor the 96-point course that produced the 67-return rally. The opponent reacts to each actual shot and draws fresh lateral position, depth, height and speed over the standard broad region. One copy enters with the final 96-point motor memory and continues updating after every successful return. Two assessment copies play the first 24 launches with weights frozen. [Ordered starts, exclusions and source checkpoints](course.json)

| First 24 new launches | Arm returns | Opponent returns | Median arm returns | Zero | Reached 5 | Reached 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before the 96 games, frozen | 153 | 176 | 3.5 | 2 | 10 | 2 |
| After the 96 games, frozen | 93 | 116 | 3 | 5 | 11 | 0 |
| After the 96 games, learning active | 158 | 181 | 5 | 3 | 13 | 3 |

Starting from exactly the same post-practice memory, online updates added 65 returns. The 95% release-bootstrap interval for the mean gain was +0.58 to +5.17 per game. Nine games improved and six shortened. On physically identical incoming deliveries, 31 were landed by both arms, three were missed by both and two were landed only by the updating arm. The older frozen checkpoint still made 60 more returns than the newer frozen checkpoint, with a paired interval of −5.79 to +0.38 for the newer checkpoint’s change. [All paired scores, threshold survival and matched balls](held-retention.json) · [Active checkpoint after game 24](live-24.npz)

Release 7776 shows learning carried between games. Both arms touched the same first incoming ball. The frozen copy returned it onto its own half and scored zero. By game 21 the active learner had acquired a different motor memory from the preceding 20 games. It returned that opening legally and played an eleven-return rally. Independent dynamics replays reproduced both scores, both actual random streams and all referee events, with zero CAD penetrations across 999 and 8,965 substeps respectively. [Frozen replay](prior-miss.json) · [Learning replay](learned-eleven.json) · [Issued joint commands](learned-eleven-tape.json.gz)
