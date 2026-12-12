# Replaying practice from the court

[Protocol](protocol.json) · [Labels](summary.json) · [Runner](../../scripts/experimental/tt947_arena_practice.py)

Initialize an isolated training arena by replaying each start through control +7. The simulator retains its own internal state. The motor works from recorded drives, public encoders and joint references. For the TT943 taped comparisons use direct recorded rates. Only binary rewards leave the training evaluator.

The isolated scorer reproduced all 39 TT943 labels and 27 of 29 original right awards. Both disagreements were actual wins after contact with the net. TT29's training search rejects a net touch and requires flight above the net, while the live court lets the ball continue and credits a legal bounce. This scorer failed the 28/29 validation requirement. Do not use for reward training. [TT948](../tt948_practice_award/protocol.json) checks a separate training reward.

Run `python -m scripts.experimental.tt947_arena_practice run 0` using slots 0, 1 and 2, then `report`.
