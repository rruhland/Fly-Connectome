# Which part of wing practice shortened four rallies?

Two of the rallies that shortened after practice became longer than either original game when the arm used its practiced movement first and its earlier motor memory for the remainder. This establishes that the changed early stroke could be useful and that the subsequent choice of movements affected the outcome. The test used the four previously observed losses and an individually chosen switch time for each, so it gives a causal comparison on those points. Choosing between memories in an unfamiliar match remains a learning task.

| Measured start | Change memory after arm return | Earlier memory throughout | Practiced memory throughout | Earlier then practiced | Practiced then earlier |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9826 | 4 | 11 | 8 | 9 | **22** |
| 2721 | 3 | 10 | 5 | 10 | 6 |
| 15345 | 1 | **13** | 6 | 2 | 3 |
| 6989 | 1 | 10 | 9 | 9 | **20** |

On 9826, the first four strokes of the 8-return and 22-return points used identical issued commands and had identical referee events through the fourth legal arm landing. Changing only the memory available for later motor decisions produced 14 additional returns. On 15345, leaving the earliest stroked ball and its subsequent body state exactly as in the 13-return game, then switching to the practiced memory, produced only two returns. On 2721, the earlier stroke sequence sustained ten with either subsequent bank. Both the preceding physical state and later action selection can matter. [All paired outcomes and first command changes](results.json)

The fixed arm, live opponent, vision, encoders, actuator limits, point clock and controller state carried through every switch. Each pair received the original measured launch and independently seeded opponent. The intervention exchanged only which frozen motor memory an action search consulted after the chosen official reward. We set the reward number in advance from the first shared incoming on which the original two arms made different legal returns. All eight crossed games ran naturally and counted every miss. The ordinary full-game roster included another eight games that tied before and after training. [Assignment](protocol.json) · [Earlier-first games](before-first.json.gz) · [Practiced-first games](after-first.json.gz)

During implementation the first counter included the measured opening launch as a paid arm return. Those interrupted preflight outputs were excluded. The corrected runs use the official scorer, which requires a preceding real paddle contact and legal landing. For each of the eight completed games the report verifies the exact credited count, the complete issued command prefix, and every native event through that landing against its archived control. [Scorer and crossover implementation](../../scripts/experimental/tt281_return_crossover.py) · [Original practice and twelve-game comparison](../tt275_wing_exposure/README.md)

Independent action-only replay reproduced every event, placement and score of all eight crossed games. The opponent supplied 89 legal deliveries from 89 eligible feeds. [Earlier-first flight audit](before-first-native.json.gz) · [Practiced-first flight audit](after-first-native.json.gz)
