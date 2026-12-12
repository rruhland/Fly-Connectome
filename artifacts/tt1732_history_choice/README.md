# Can the same observations help choose the stroke?

Use the four TT1651 movements with the existing [TT1602](../../scripts/experimental/tt1602_transfer_values.py) margin, feedback rule and 97 paired practice experiences. Substitute the [TT1730](../tt1730_approach_history/README.md) observation for TT1546 in all five value estimates. Each online learner sees only the reward of its selected movement. The two comparisons start separately. The original observation reproduces the TT1651 policy table exactly.

| Historical approaches | Ordinary | Online TT1546 | Online history | Frozen history | Cold history |
|---|---:|---:|---:|---:|---:|
| TT1543 and TT1605, 52 shots | 28 | 30 | 26 | 28 | 26 |
| TT1652, 28 shots | 17 | 17 | 18 | 17 | 18 |

On the last TT1652 approach, launch 4853, online history selected movement two, the only successful alternative. Frozen selected four. Dropping each previous launch separately and recomputing all subsequent updates left the online choice unchanged, including when removing earlier experience on 4853. Cold earned its extra award on 4222 instead. The gain was too small and inconsistent to recommend changing the player.

These are exploratory comparisons after examining both warning panels, using previously measured outcomes on fixed approaches. The +4 variant changes the selection cue only. The physical intervention still uses its +6 target. No full games were run.

[Scores, choices and deletion audit](summary.json) · [Runner](../../scripts/experimental/tt1732_history_choice.py) · [Reproduction](../tt1730_approach_history/README.md)
