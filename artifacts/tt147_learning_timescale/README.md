# Which earlier experiences sustained 72 returns?

The centered SO-101 made **72 legal returns and the reactive opponent made 73** in one 115.47-second point. It was the second assigned game. The opponent independently drew four continuous target coordinates per reception within the standard reach envelope and physically intercepted each preceding ball. Delivered lateral positions ranged from −262 to +263 mm, with 34 consecutive changes larger than 200 mm. Received speeds ranged from 3.15 to 4.74 m/s. The arm faced 27 left, 21 middle and 25 right arrivals. It returned all 69 higher balls and three of four low wings. It received zero low central balls and made every contact with the same paddle face. Replay verified a single launch, all 6,929 controls, all 73 draws and positive clearance at 55,425 physics samples. [Watch the entire 72-return rally](watch-72.mp4) · [Full physical proof](boundary-frozen-game-002-72.json) · [Issued commands and referee history](boundary-frozen-game-002-72-tape.json.gz)

| What the arm could reuse on release 9884 | Own returns | Opponent returns |
| --- | ---: | ---: |
| Prior 72-game teaching bank | 17 | 18 |
| Same bank plus one seven-return game, held fixed during this point | 72 | 73 |
| Same bank plus that same game, with updates during this point | 29 | 30 |

The short practice game took 19.57 CPU seconds and added 29 motor fragments. They displaced 29 older entries. The bank that began the record can be loaded directly. [Exact motor checkpoint](../tt152_single_game_transfer/single-game.npz) · [Practice provenance](../tt152_single_game_transfer/single-game.json)

For the other games, each counterfactual began with the memory the fully online learner had actually earned **before** that game. Each branch freezes just that one point and is then discarded. These branches do not constitute a separate serial training course. Over 24 games, freezing the original bank throughout produced 187 arm returns, median six. Freezing at each factual boundary gave 210, median 3.5. Immediate online updates gave 130, median 3.5. Compared with each boundary clone, immediate updates lengthened three games, shortened three and tied 18. Both players succeeded on 90 identical incoming balls and missed 16 together. The differences in scores arose after return trajectories diverged. Three cases account for most of the 80-return deficit. The 95% paired interval was −8.00 to +0.29 returns per game. [All 24 counterfactuals](boundary-frozen.json.gz) · [Full matched results](results.json)

The 72 game was identified by its result. The TT152 replication compares the one game's checkpoint against its exact predecessor on 24 independent fresh releases, alongside the remaining assessment cases. TT151 plays an actual continuous course with motor consolidation between games and tests whether successful responses to previously difficult arrivals merit immediate retention. [Transfer assignment](../tt152_single_game_transfer/protocol.json) · [Consolidation assignment](../tt151_motor_consolidation/protocol.json)

The previous and post-practice frozen policies agreed for the first 8 earned returns. The two copies starting with identical post-practice memory agreed for the first 11. Separate physical replays reproduced both comparison tapes. [Pairwise first differences and replays](record-controls.json)
