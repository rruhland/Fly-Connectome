# Did the earlier correction activate on new games?

No. The [earlier correction](../tt1243_early_game/README.md) inspected 15 slow movements on the new panel. All stayed within the threshold. The prior and candidate players issued identical commands throughout, earning identical scores. **Keep the incumbent.** There is no estimate of the correction's effect on a new shot from this panel.

| Measure | Both players |
|---|---:|
| Legal returns in order | 5, 1, 1, 5, 1, 7, 4, 1, 1, 0, 4, 3 |
| Median | 2 |
| Immediate failures | 1/12 |
| Opponent replies | 32/33 |
| Returns on multiple changes | 18/27 |
| Returns on consecutive multiple changes | 10/15 |

Each branch continued independently from the [TT1205 corrected memory](../tt1205_blocked_feed/README.md) with the TT1180 switching opponent and static clamp guard. The first streak reached three, survived an opponent miss and added two after an unpaid replacement serve. The tenth start failed on its first playable delivery. The arm touched the ball and sent it long. No immediate clamp obstructions occurred. The opponent reply rate was below the 99% aim.

The [native reissue](summary.json) verified all 4,970 commands and 88 racket contacts. One reissue sufficed because all points, actions and event records matched across both players. The [check log](center-checks.json) contains 30 entries, recording live decisions and their independent reconstruction in order after every game. The [tests](../../tests/test_tt1255_early_transfer.py) independently identify the eligible times in the public sensory history and check the two copies. The original gripper geometry remains in use.

[Protocol](protocol.json) · [Runner](../../scripts/experimental/tt1255_early_transfer.py) · [Reference](prior.json) · [Candidate](center.json)
