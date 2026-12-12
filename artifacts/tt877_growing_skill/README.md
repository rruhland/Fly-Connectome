# A third movement rarely got a turn

[Plan](protocol.json) · [Scores](summary.json) · [Code](../../scripts/experimental/tt877_growing_skill.py)

Follow TT873 with the other 12 TT783 openings and a TT821 left practice partner. The new player can use a third movement based on the seven successful TT875 left demonstrations. It applies the TT822 phase correction and encoder feedback. Both players carry timing and competence updates across the twelve points. The new skill starts with the same Beta prior as each earlier skill. Only actual player outcomes update the chosen skill.

Both players earned 47 legal returns, all answered. On 28 left cues the old policy earned 19. The new player made one different choice on point nine, where both movements failed. A new motion learned from repairs can remain unused when earlier skills have many successes nearby. Stop this rule. [TT878](../tt878_unused_movement/protocol.json) isolates the movement from its learned selection. Combined cost 154 worker CPU seconds.

Run `python -m scripts.experimental.tt877_growing_skill 0`, worker 1 and `report`.
