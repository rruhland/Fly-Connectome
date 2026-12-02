# Actual reachable shots from a reactive opponent

The opponent chooses a physically supported option before contact on each incoming ball. It first tries an independently randomized sector and target. If its own mechanics cannot produce that shot, it can select a different pre-sampled reachable one. Its decision has no access to the arm’s future action. The game continues with the actual ball after impact. [Opponent](../tt263_reactive_opponent/README.md) · [Assignment](protocol.json)

In twelve assigned full games, the previously trained entry policy made **57 legal returns on 69 delivered balls**. Eleven games included a legal arm return, six reached five, two reached eleven, and the median was 4.5. The powered opponent physically delivered on all 69 legal feeds, choosing an alternative to its first choice on 24. Independent native replay reproduced every game. Fifty-four arriving balls crossed a timed attained arm patch, and the other fifteen contacted the actual blade earlier. [Full entry tape](entry.json.gz) · [Native flight audit](../tt263_reactive_opponent/entry-native-audit.json.gz)

| Selected receiving region | Arm legal returns | Actual deliveries |
|---|---:|---:|
| Core | 30 | 30 |
| Forward-low | 8 | 9 |
| High | 5 | 5 |
| Left wing | 9 | 13 |
| Right wing | 5 | 12 |

Thirty-nine of the 69 actual deliveries were aimed outside the inner region. Early touches physically demonstrate reach; some occurred before the ball got as far as its planned receiving patch. The losses concentrate on the two wings. Comparison with the endpoint of twelve online inner practice games uses identical random streams on these same releases. [Near and far motor tapes](entry.json.gz)

Repeating these twelve held points with the frozen bank earned after all twelve inner practice games gave **53 arm returns on 65 deliveries**. The median fell from 4.5 to 3. Three points grew longer, six shorter and three tied. The paired mean change was −0.33 returns per game, with a release-bootstrap interval from −3.17 to +2.50. All eighteen physically identical offered balls had the same outcome in both runs. The inner course supported long rallies and a within-game learning effect, but did not improve the net wider score on this panel. [Matched results](results.json) · [Carried motor and referee tapes](carried.json.gz)

Independent replay of the carried arm's twelve games reproduced all referee events, placements and scores. The far opponent delivered all 65 eligible feeds. Fifty incoming balls reached a positive timed patch and fifteen physically touched the arm earlier. Taken together, the paired evaluations produced 134 real legal feeds and 134 real legal deliveries. [Carried native audit](carried-native.json.gz)
