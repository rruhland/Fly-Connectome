# Fresh comparison of contact-offset credit

[Design](protocol.json) · [Prior](prior.json) · [Offset](offset.json) · [Matched changes](summary.json) · [Source](../../scripts/experimental/tt969_mixed_offset.py)

Use TT957 end memory in both roles on 24 newly allocated mixed streaks. Adopt the two learned movement changes from TT968 in the offset role. Keep all other learning and the physical partner unchanged.

| Player | Median | Total | Immediate failures | Partner replies | CPU seconds |
|---|---:|---:|---:|---:|---:|
| Prior | 4 | 118 | 0 | 118 | 275 |
| Offset | 4 | 104 | 0 | 104 | 260 |

First changed actions came at +10 in 16 games. Two saved the shot and none lost it. One game first differed at onset through the carried state. Earlier wins could change the later incoming shots. Neither player reached 30. The prior scored 4/7 on actual high contacts, 4/10 low, 16/19 left and 9/17 right. The offset player scored 2/2, 3/13, 15/16 and 5/14 respectively. Keep the prior. An activation may be absent from the final eligibility record if the controller replaces that record later in the swing. The comparison uses the issued actions directly.

Run the module with `prior 2`, `offset 3` and `report`. Saved actions, online history and legal returns can be checked without new enrollment.
