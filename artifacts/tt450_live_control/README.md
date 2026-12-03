# Using new motor experience within the same rally

The starting arm is the direct camera/encoder player that learned from 24 ordinary TT444 practice points. Both copies start with its exact earned movements. They choose from the same feasible joint changes and can use earlier successes on any supported receive, including later balls. Each can also explore on later exchanges. The visual inputs, independent opponent requests, and normal point endings are identical.

The live learner adds the actual chosen action and its outcome when the referee and measured outgoing motion resolve it. A recently powered alternative can be used again on a compatible body/flight state if separate earlier experience supports it. The comparison player buffers each outcome until the point ends. Each player then carries its own resulting experience into subsequent points. Exploration uses a common seeded generator per point. Their actual experiences can differ after their actions diverge. Occasional independently sampled unmodified actions teach ordinary motor competence. No restored ball or unissued alternative supplies training data.

Both learn for 24 new points. The evaluation freezes their resulting memories and the original acquired player on the same 16 additional starts. The pictured arm has a fixed base; the opponent’s placements vary continuously in the same central reachable family used by TT444. [Prospective allocations and exact inputs](protocol.json) · [Controller and training](../../scripts/experimental/tt450_live_control.py)

## Course and independent games

| Player | Own legal / far deliveries | Powered answers | Median | Zero / at least five | Longest |
|---|---:|---:|---:|---:|---:|
| Within-point learning, 24 practice points | 62 / 84 | 62 | 2 | 7 / 5 | 9 |
| Between-point learning, same 24 starts | 63 / 85 | 63 | 2 | 7 / 5 | 10 |
| Acquired starting player, 16 fresh starts | 38 / 54 | 38 | 1 | 4 / 3 | 12 |
| After within-point practice, same 16 | 38 / 53 | 37 | 1.5 | 4 / 4 | 9 |
| After between-point practice, same 16 | 38 / 53 | 37 | 1.5 | 4 / 4 | 9 |

The timing of a real reward changed commands in two of 24 practice points. On 9306 both players tried elbow− and earned an answer. On the very next ball the live learner used elbow− again, while the delayed learner chose elbow+. Both returned it and finished with two. On 11770 the same successful exploration on receive seven led the live player to reuse elbow− on eight. Both returned that identical eighth ball, and the points finished with nine versus ten. In the other 22 games all issued commands agreed. Each explored on nine actual later receives. Every point stayed in the comparison, including two practice starts with no legal feed.

Both final policies issued identical commands across all 16 independent games. Relative to the starting player, the update extended four points and shortened three, including 12 to four. It gained one powered answer on an exactly matched incoming ball and lost none on exactly matched arrivals. Changed earlier trajectories still cost real later returns. Median improved by half a return, while total legal returns tied and one fewer received a powered answer. Updating sooner enabled immediate reuse without improving overall results here. Preserve the acquired TT444 player for the next architectural change. [Native comparisons](results.json) · [Training and held action/score records](.)
