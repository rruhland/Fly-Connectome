# Using the next outcome during paired practice

[TT1025](../tt1025_reply_credit/README.md) found a delayed cost to braking. In TT966 practice the TT968 training policy had gained four immediate returns from each edit. Test a simple filter in the TT969 game order. Start each edit at zero and allow it when its cumulative new evidence is nonnegative. Add the difference between the paired immediate outcomes. For delayed credit also add the next award difference when both returns paid, both had real replies and a common next controller reproduced both tapes. Apply updates only to later assignments. Practice sees both saved branches even when the filter would have declined the edit. A deployed player would need paired practice data to do this.

Immediate feedback alone ended at +2 for lowering pitch and 0 for braking. Adding the next outcome gave +4 and −2 respectively. The first negative sign after game 14 stopped braking in subsequent games. On game 19 at least five returns survive, up from four. The evidence that stopped braking came from a changed partner target. Removing that example would have left braking active on game 19.

## What can be inferred about actual scores?

Reconstruct each game from that game's **prior** starting memory, updating within the game. Try the filtered controller on both native records from the start. Use only the longest consistent prefix. End the evidence as soon as an active command differs. A prior legal return remains earned. Missing continuations could score arbitrarily many additional returns. The median interval replaces every unknown final score first with this lower bound and then with infinity. This is a historical replay with per-game memory resets. It cannot establish a continuous online score.

| Rule | Complete histories out of 24 | Minimum total | Possible median |
|---|---:|---:|---:|
| Immediate | 21 | 93 | 3.5–4 |
| Immediate and delayed | 19 | 93 | 3.5–4 |
| Pitch reduction alone from start | 15 | 100 | 3.5–5.5 |

The pitch-only comparison was chosen after inspecting the evidence. None of the filters can reach a median of 30 on these starting states. Keep the delayed result as an attribution diagnostic. Leave the live motor unchanged.

[Results](summary.json) · [Code](../../scripts/experimental/tt1026_delayed_filter.py)

Run `python -m scripts.experimental.tt1026_delayed_filter` after TT1025.
