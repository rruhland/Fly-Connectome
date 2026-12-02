# Where the wider opponent actually delivered

Across the sixteen fresh starts, both frozen policies faced only positively verified reachable offers. Before wing practice, 65 incoming balls crossed a previously attained stock paddle patch at a compatible time, and the arm physically touched the other eight. After practice the corresponding counts were 80 and 19. All 172 actual far deliveries and all 30 missed arm returns remain in the totals. [Before action-only replay and witnesses](before.json.gz) · [After replay and witnesses](after.json.gz)

| Sixteen complete games per bank | Before 40 wing-practice points | After |
| --- | ---: | ---: |
| Legal arm returns / actual far deliveries | 58/73 | 84/99 |
| Median arm returns per start | 1 | 2.5 |
| Games reaching five | 3 | 6 |
| Sampled workspace cells receiving a ball | 31/67 | 34/67 |
| Sampled cells with a returned ball | 29/67 | 29/67 |
| Cells reached from five distinct starts with at least 90% returned | 0/67 | 3/67 |

The opponent supplied 73/73 and 99/99 when given a legal feed. The same recorded opening (5879) went long in both cohorts before the far player got a legal ball. On releases 9759 and 8098 the earlier arm struck its final shot onto its own half. The far player had already drawn its next proposed delivery when each near fault resolved. Neither draw could produce a legal incoming ball. Both faults count as learner misses. [Every undelivered request](results.json) · [Assigned games and exact matched-ball changes](../tt278_fresh_cell_transfer/README.md)

![Actual delivered balls and returns](fresh-coverage.png)

Gray cells measure 10 cm laterally by 5 cm vertically. Each contains a paddle pose attained by at least two calibration releases or actuator programs. Each ball contributes one location, using its achieved timed patch in the selected region if present, or its actual blade contact otherwise. A scored mark says the arm returned a ball whose incoming path went through the plotted location. The blade may have struck it later. Projecting depth onto this grid also means separate depths can share a square. On a coarser 15 cm by 10 cm grid both policies returned at least one ball in 18/31 sampled cells. A wider or better sampled patch map alone cannot establish consistent rallying. [Calibration and grid sensitivity](../tt272_reachable_coverage/README.md) · [Shifted and coarse counts](results.json)

The independent observer replayed motor commands only. For every point the events, placements and official score had to match the complete archived moving game. All reach checks used actual post-bounce flight up to the first near contact or point ending. The near actor received none of the atlas, target or replay data.

[Watch the 30-return point at simulation speed](watch.mp4). This is the longest of the sixteen after-practice games. It shows one physical launch and 30 legal arm returns against 31 from the opponent over 51 seconds. Its 31 incoming bounces occupied 22 different 10 cm squares on the receiving half. They spanned 60.5 cm laterally and 46.4 cm in depth, with 19.7 cm median displacement between consecutive bounces. Speed immediately before the bounce ranged from 4.09 to 6.14 m/s. The arm-only counter excludes the initial measured launch. Re-rendering reproduced the original events, and a separate full-CAD replay checked 24,486 states including the initial pose with zero penetrations. [Film receipt](watch.json)
