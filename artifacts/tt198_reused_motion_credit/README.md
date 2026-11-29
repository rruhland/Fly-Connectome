# Learning when to reuse a joint movement

Across 24 complete games, the SO-101 made 151 legal returns when the policy remembered the outcome of reusing a movement, compared with 129 under ordinary online learning. Both began with the same motor memory acquired in 48 earlier games. They received the same initial launches and the same sequence of random opponent requests. Changed successful shots can give the opponent a different ball to return. [Assignment](protocol.json) · [All games and comparisons](results.json)

| Measured on the original arm | Ordinary | Learned reuse |
|---|---:|---:|
| Arm / opponent legal returns | 129 / 152 | 151 / 174 |
| Median arm returns | 3.5 | 4.5 |
| Games ending at zero | 7 | 5 |
| Games reaching 5 / 15 | 11 / 2 | 12 / 4 |
| Longest game | 22 | 22 |
| Simulated seconds / total CPU seconds | 243.7 / 372.6 | 279.2 / 379.5 |

Every actual success continued to enter the motor memory. The additional learner recorded a camera/encoder context when a previously earned motion was directly reused, then associated it with the actual payment or miss on that approach. Other intervening motor commands can influence that outcome. Similar later contexts gave historically successful roots higher priority and repeatedly failed ones lower priority. Each query preserved the two nearest roots and the original search budget. Across 700 lookups, 93 candidate lists changed order and 27 admitted an alternative from outside the usual seven. The table acquired 57 positive and four negative examples. Neither the drawn target nor the referee’s three-dimensional ball state enters the table. [Learner](../../scripts/experimental/tt198_reused_motion_credit.py) · [Earned reuse memory](earned-reuse.json) · [Final motor memory](live.npz)

Ten games improved, three shortened and eleven tied. The release-paired mean gain was 0.92 returns, with a bootstrap 95% interval of −1.04 to +2.71. Across 81 physically identical incoming opportunities, both policies returned 69, both missed ten and the learned arm rescued two. Those identical opening balls became games of two and four consecutive own returns. Both opponents physically answered. Independent single-launch native replays of all four complete points verified 8,011 CAD samples without penetration. All seven measured low central offers in the new arm still went unreturned. [Native witnesses, controls and witnesses’ hashes](verified-rescues.json) · [Complete issued commands and referee tapes](live.json.gz)

The observed improvement includes the influence of different motor experience after the branches diverge. The next experiment carries forward the same complete motor and reuse history, then compares true associations to randomly reassigned outcomes preserving the complete label counts within each learner. [Follow-up assignment](../tt204_confirmed_reuse_outcomes/protocol.json)
