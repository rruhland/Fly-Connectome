# Continued wide play through a full turnover of learned motor fragments

The next 21 ordinary online points replaced every learned fragment that had been in the 768-row archive before the expanded-opponent course. The later frozen learner made fewer returns on the same twelve fresh starts. The difference included a real loss on an identical core opening. Keep the checkpoint after the first eight games as the current reference while testing retention.

| Twelve new starts per bank | After original eight games | After 21 additional games |
| --- | ---: | ---: |
| Arm returns / physically delivered opponent balls | 73/83 | 45/55 |
| Median arm returns | 3.5 | 3.5 |
| Zero-return starts | 4 | 5 |
| Reached 5 / 15 / 30 / 100 | 6 / 1 / 0 / 0 | 6 / 1 / 0 / 0 |
| Longest point | 24 | 15 |

Two starts improved, three declined and seven tied. The paired mean difference was −2.33 returns per start, with a bootstrap 95% interval from −6.33 to +0.67. Removing the largest score change (24→6 on 2866) leaves a 10-return aggregate loss. Both banks had one undelivered ball on an eligible far feed. Starts 3716 and 4629 remained in the totals at zero for both. [Full scores, offers, matched balls and far proposal ledger](results.json) · [Middle checkpoint evaluation](before.json.gz) · [Final checkpoint evaluation](after.json.gz)

Fourteen incoming receipts matched exactly across the two policies. Eleven were paid by both and two were missed by both. On release 11352, both arms touched the same incoming core ball. The earlier bank returned it legally and the full point reached fourteen. The later bank sent its shot onto its own half. Native separation speed toward the opponent stayed close to 3.4 m/s, but upward speed fell from 2.84 to 2.25 m/s. An independent replay of both points verified all commands' resulting placements and referee events, with zero arm penetration in 13,110 CAD samples. [Matched-ball witness](native-changes.json)

The course began from the actual TT287 exit and followed the earlier unplayed training suffix in order. The 21 complete points earned 96 legal returns from 115 legal offers. The learner inserted 478 new reward-associated fragments on top of 306 from the first eight points. It crossed the turnover condition at 784 total insertions and finished that point. None of the pre-course learned rows remained. Static calibration, the ordinary candidate generator, and the base model were available throughout. Most of the 306 fragments acquired during the first eight games were still present. Retention loss could arise from evicting earlier support or from new alternatives displacing productive actions during search. This comparison by itself cannot separate those causes. [Unchanged course and assignment](protocol.json) · [Live action tape](live.json.gz) · [Exit checkpoint](live.npz) · [Turnover receipt](boundary.json)

## Replaying the original learner on the second panel

The same twelve launches yielded 33, 73 and 45 total legal arm returns for the learner before the course, after eight practice games and after another 21 games, respectively. The first eight improved five starts and tied seven. On launch 11352 the three successive checkpoints scored 0, 14 and 0. Each arm touched the identical opening. Only the middle checkpoint returned it legally. This identifies an acquired skill that later practice lost.

Across both disjoint twelve-start panels, the original learner earned 95 returns from 116 actual opponent deliveries. The learner after eight games earned 211 from 232. Median returns rose from 2 to 5.5, starts reaching five rose from 8 to 13, and starts reaching fifteen rose from 1 to 5. Thirteen pairs improved, two declined and nine tied. These are frozen evaluations of learning from the same eight online practice games. The original checkpoint comparison on the second panel was added after the middle and late scores were known. Every preassigned launch was retained. Later shots within a point depend on what the arm returned. [Second-panel pairs and delivery ledger](origin-comparison.json) · [Original checkpoint control tape](origin.json.gz) · [First panel](../tt287_ordinary_cell_learning/results.json)
