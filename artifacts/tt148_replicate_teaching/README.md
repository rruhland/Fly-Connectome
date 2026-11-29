# Does expanded joint exploration help when ordinary play starts stronger?

The earlier teacher improved frozen transfer from a relatively weak motor bank. Here the same teacher trained from an earlier checkpoint that had already produced a 67-return ordinary game. Both the original and teaching arms played the entire 96-point assigned course. It contains 24 measured releases, each with four separate opening and reply streams. The actor saw ordinary stereo and encoders, used the original hardware limits, and kept genuine paid movements as the games unfolded. [Design](protocol.json) · [Physical compatibility check](compatibility.json)

| During acquisition | Own returns | Median | Reached 15 | Zero | Best |
|---|---:|---:|---:|---:|---:|
| Ordinary | 633 | 3.5 | 9 | 21 | 67 |
| Expanded search | 568 | 4 | 10 | 20 | 24 |

The extra search ran in 227 windows across 86 games, using 31,780 first-stage candidates. It issued a different plan in 38 windows across 28 games. Its measured search time was 160.88 CPU seconds, included in the full training loop. The two courses saw different later balls when previously returned shots diverged. Fewer total returns with a slightly higher median during training leave open whether ordinary control can use the acquired movements more effectively afterward. Two preassigned 24-release frozen examinations remove all extra search. [Acquisition costs and matching](training.json) · [Final teacher checkpoint](teacher.npz)

## After removing the search teacher

Each of the two assessment decks had 24 distinct training-disjoint releases. The decks were also disjoint from one another. Both motor banks froze throughout each examination and used ordinary search.

| Held deck | Ordinary own / opponent | Teacher own / opponent | Median ordinary → teacher | Reached 15 ordinary → teacher |
|---|---:|---:|---:|---:|
| Earlier course exam | 93 / 116 | 128 / 151 | 3 → 5 | 0 → 1 |
| Separate transfer exam | 170 / 194 | 177 / 201 | 4.5 → 4.5 | 4 → 4 |

The larger gain was +35, with eleven games longer and seven shorter. The interval for the mean paired gain was −0.67 to +3.63 per game. Two shared previously missed balls were returned by the taught bank and one shared ball was lost. The second deck yielded +7 with nine longer, nine shorter, and identical outcomes on the 25 matched incoming balls. The gain in the earlier 72-game teaching experiment did not replicate at the same magnitude. More search sometimes teaches a reusable movement, but its value depends on the starting bank and the opponent stream. [Both assigned examinations](results.json) · [Earlier larger improvement](../tt130_search_transfer/README.md)

Fresh dynamics replay verified the three opposite outcomes on the earlier exam. The trained bank turned the exact opening misses on 13250 and 7776 into 12- and two-return games. On 8866 it dropped a six-return game to zero. The six full tapes had one launch apiece and zero CAD penetrations. [Independent replays](old_exam-shared-rescues.json)
