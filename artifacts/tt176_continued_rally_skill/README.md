# Does postponing later movement updates keep extending rallies?

The SO-101 played 96 complete games against the physical reactive opponent. Every new incoming ball followed a continuous random draw under the original law. The first three paid returns of each game could immediately influence the next action. Later acquired movements entered the bank and became available for search at the next game. The learner started from its actual 48-game checkpoint and carried memory across all 96 points. Each of 32 opening releases appeared three times in independently shuffled order with fresh opponent draws. [Assignment](protocol.json) · [Source practice](../tt166_stable_rally_learning/README.md) · [Native implementation parity](parity.json)

| Practice games | Arm returns | Opponent returns | Games reaching 5 | Games reaching 15 |
| --- | ---: | ---: | ---: | ---: |
| 1–32 | 204 | 234 | 16 | 3 |
| 33–64 | 137 | 166 | 13 | 0 |
| 65–96 | 184 | 214 | 13 | 2 |

In total the learner made 525 legal returns at 24.10 CPU ms per control. Median rally length was 3.5 own returns, 24 games ended at zero, and the longest reached 29. In the final visit to each release, 13 rallies lengthened, 15 shortened and four tied relative to its first visit. Subsequent aims changed on each visit. At the common receiving plane the arm returned 362/372 ordinary-height wings and 145/164 ordinary-height centers, versus 18/57 low wings and 0/21 low centers. The per-game file also includes the original approach-specific projection, which can classify a ball differently. [Revisits and fixed-plane coverage](fresh-draw-revisits.json) · [Complete command and event tapes](stable.json.gz) · [Final learned memory](stable.npz)

| Same initial bank, first 16 games | Arm returns | Median | Games reaching 15 | Best |
| --- | ---: | ---: | ---: | ---: |
| Postpone updates after three | 108 | 4.5 | 2 | 29 |
| Apply every update immediately | 105 | 4.5 | 1 | 32 |
| Freeze updates | 132 | 6 | 2 | 40 |

On 65 physically shared offers the two learning rules always agreed on the legal outcome. The frozen controller returned one shared incoming ball that the phase-dependent learner missed. This experiment does not establish a sustained advantage from postponing updates. The 96-game comparison with a learner that also used ordinary immediate updates throughout its preceding 48 practice games measures the cumulative effect of update timing. [Paired scores and learning exposure](results.json) · [Frozen controls](frozen.json.gz) · [Immediate updates](ordinary.json.gz) · [Continued ordinary learning](../tt187_continued_ordinary_skill/protocol.json)

The higher-rate camera condition scored 115 on the first 16, lowered the median to 3.5 and cost 53.02 CPU ms per control. It failed its promotion criteria. [Camera comparison](camera-duty/README.md)
