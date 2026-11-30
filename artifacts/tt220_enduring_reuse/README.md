# Does feedback on reused movements still help after 96 games?

Across all 96 scheduled full points, the reuse learner made **625 legal arm returns** and the opponent made **715**. Ordinary learning on the same initial motor memory and assigned streams produced **507 arm / 596 opponent**. The reuse learner's median reached five, versus three. Fifteen games reached fifteen arm returns, versus nine. However, freezing the final checkpoints on all 24 existing held streams gave 155 arm returns with reuse, versus 164 with ordinary learning. The practice advantage did not persist on that exam. [Full results and per-release comparisons](results.json) · [Previous 96-game ordinary course](../tt187_continued_ordinary_skill/README.md)

| Chronological practice games | Reuse learner | Ordinary learner |
|---|---:|---:|
| 1–24 | 151 | 129 |
| 25–48 | 119 | 143 |
| 49–72 | 165 | 126 |
| 73–96 | 190 | 109 |

Every point began from the previous game's attained motor and outcome memories. The same 32 measured releases recurred in three shuffled visits with fresh opening and reply streams. The four blocks in the table are 24-game checkpoint boundaries. The additional movement feedback improved 39 games, shortened 24 and tied 33. The paired mean gain was 1.23 returns per game, with a bootstrap interval from −0.35 to +2.82. The learner kept 234 confirmed movement-use outcomes across all 96 points. Its best point reached 34, versus 31 for ordinary learning. [Last 24 complete training tapes](live.json.gz) · [Endpoint motor bank](live.npz) · [Endpoint outcomes](final-reuse.json)

The final held exam had eight games longer, eight shorter and eight tied. Each arm's median was 3.5 and three reuse games reached fifteen, versus six ordinary. Across practice, 156 actual incoming balls had exactly matching native far hits and near bounces in both arms. Four switched from missed to paid and none switched from paid to missed. At the held endpoint one shared ball switched from paid to missed. Differences later in divergent rallies can follow a changed successful return that alters the opponent's physical contact. [All held exam commands](exam.json.gz)

Across the reuse course, 406/419 ordinary wing and 193/216 ordinary center offers were returned, versus 26/63 low wings and 0/17 low centers, using lateral position and height at the same receiving plane. Difficulty near the lower part of the reachable workspace remains a constraint even with the extra practice scores. A separate 216-game stream follows new randomly drawn trajectories and tests retention at two boundaries. [Long course](../tt216_long_online_course/README.md)

Independent native replay reproduced all four practice rescues and the one held regression. Each recovered opening was legally answered. The four released games finished 2, 4, 1 and 1 arm returns respectively, compared with zero on the identical incoming openings. Held release 5558 fell from three returns to zero. The ten complete single-launch points passed 17,114 CAD samples without penetration. [All paired physical receipts](same-arrivals.json)
