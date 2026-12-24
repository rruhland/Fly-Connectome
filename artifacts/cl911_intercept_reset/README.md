# CL911 · Remembering earlier optical evidence helped on the next starts

[Protocol](PROTOCOL.md) · [Command comparison](../../scripts/continual/intercept_reset.py) · [New games](../../scripts/continual/intercept_reset_play.py) · [Audit](../../scripts/continual/intercept_reset_score.py) · [Results](results.json)

**Retaining the optical gain across starts added 29 legal returns.** On the same 24 starts as [CL909](../cl909_intercept_games/README.md), the player that reset at every new game made 130 returns with median four. Carry made 159 with median five. Both reached 19, both had zero immediate faults and the opponent answered every legal shot. The gain was 16 and 13 over the two halves. Carry improved seven games and shortened one by two returns. It retained 21 extra returns after dropping the largest paired advantage.

Both learners start with exactly the same acquired movement bank. Both update when the later optical measurement is available, including at failed strokes. The comparison clears the gain statistics at each arm fault, preserving updates within a rally. Reconstructing all commands from empty memory yielded identical trajectories for 12 games. For those we retained the already verified native evidence with new learner histories. The remaining 12 required fresh simulation from launch. Checked the first differing command on identical observations, then the complete native events, placements and scores. The 12 changed games produced eight different streak lengths. A separate fit on each game's earlier observations reproduced the reset gains.

This is a post hoc control using the same panel. It strengthens evidence that earlier games mattered, with no test here of retention across different skills or generalization to new devices. It is also possible a well-chosen constant gain achieves similar results. The fixed unit comparison reached 144.

Run with committed CL909 results in the same disposable environment. An initial attempt to re-enter the native drive context within one process failed. The retained comparison runs play and verification in separate processes. Recorded CPU 310.45 seconds for the retained evidence.

```sh
python -m scripts.continual.intercept_reset
python -m scripts.continual.native_batch intercept_reset_play 0 1 2 3
python -m scripts.continual.native_batch intercept_reset_play 4 5 6 7
python -m scripts.continual.intercept_reset_score
```
