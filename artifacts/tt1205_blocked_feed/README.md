# A blocked reply preserves the streak

The fifth [prior game](../tt1203_fresh_switch/prior-04.json.gz) earned three, received an unpaid replacement serve after an opponent miss, and earned a fourth. At the next opponent bounce the ball hit the table clamp simultaneously. There was no playable time. The raw scoring gave the arm a loss and stopped the streak. Repeating the game preserved all four returns, omitted that one negative learning update, gave no credit for the next serve and earned four more before the arm failed.

The [new run](summary.json) repeated all 12 prior assignments, carrying memory across starts. It matched the original commands and public credit through the obstruction. On every point it checked the direct learner's actions against public measurements and the resulting raw memory. It separately reconstructed corrected memory from legitimate outcomes. Independent native reissue matched 4,655 commands and 85 racket contacts. All original events and automatic rulings remain in the point files, alongside the revised ruling for each point. The only exemption is simultaneous opponent bounce, clamp collision and point termination without arm contact. Later fixture collisions still count.

| Result | Corrected prior | Added examples |
|---|---:|---:|
| Complete streaks | 12 | 12 |
| Legal returns | 31 | 25 |
| Median | 2 | 2 |
| Longest | 8 | 5 |
| Immediate failures | 0 | 0 |
| Playable replies per arm return | 29/31 | 25/25 |

The [added branch](../tt1204_fresh_witness/added.json) had no obstruction. On the seven matched first changes the added bank saved zero and spoiled one. Do not promote it. These are retrospectively corrected practice data. Prospective games should use the [guard](../../scripts/experimental/tt1220_clamp_guard.py) to prevent a bad delivery in the first place.

The initial verifier used the older memory class and rejected the first digest before saving a game. The [run](../../scripts/experimental/tt1205_blocked_feed.py) binds the TT994 memory class during command reconstruction, as in TT1203. [Protocol](protocol.json)
