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
