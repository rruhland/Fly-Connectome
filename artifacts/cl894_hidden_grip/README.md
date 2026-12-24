# CL894 · Four net opening wins from the legal bit

[Protocol](PROTOCOL.md) · [Branches](../../scripts/continual/grip_sessions.py) · [Learner](../../scripts/continual/session_effects.py) · [Score](../../scripts/continual/session_effects_score.py) · [Results](results.json) · [Tests](../../tests/test_session_effects.py)

**Pass on the matched decisions.** Two panels of 24 distinct openings each were reused with opposite orders of the grip changes. In 96 decisions the learner using only the legal bit rescued 12 and lost eight relative to frozen. After its own successes it rescued seven and lost four. After failures it rescued five and lost four. Those splits condition on the learner's own trajectory. They do not isolate the causal value of learning after a failure.

## What the player learned

During practice CL510's 24 openings were available under three conditions, each with three wrist movements. The normal movement and the two possible adjustments earned 21/16/10, 16/0/22 and 11/22/0 legal returns respectively. The conditions differ by a twist of 0, +.16 or −.16 rad. Compared with [CL132](../cl132_hidden_grip/README.md), the learner uses empirical action effects for each practice session and considers whether today's action will reveal which movement to use next. It assumes neither an angular translation nor previous knowledge of how an adjustment will affect the ball.

For each later shot, choose a movement before seeing its result. Update the belief over sessions from only the chosen outcome. Use a mixture with 15% uniform probability for possible changes. The frozen control leaves this belief uniform, and the reversed control swaps the two adjustments during updates only. The half score is a separate experiment with an explicit public left/right award on legal returns. Only the diagnostic receives the correct family. Test on CL488 and CL523 with six shots each at normal, one tilt, opposite tilt and normal again. Test twists are ±.20 rad. The first four commands and all non-roll joints remain identical. All simulations use native starts, independently reissued commands and the historical player's recorded optical adjustment.

| Policy | Legal | Also legal at both ±1 mm | CL488 / CL523 legal | Start / tilt / reversal / restored |
|---|---:|---:|---:|---:|
| Frozen and plain | 63 | 53 | 35 / 28 | 22 / 11 / 8 / 22 |
| Beta learner from scratch | 62 | 52 | 35 / 27 | 22 / 11 / 8 / 21 |
| Legal bit, greedy | 65 | 54 | 34 / 31 | 22 / 13 / 10 / 20 |
| Legal bit, two decisions | 67 | 56 | 37 / 30 | 22 / 14 / 11 / 20 |
| Reversed, legal bit | 58 | 50 | 32 / 26 | 22 / 9 / 6 / 21 |
| Half score, two decisions | 68 | 57 | 39 / 29 | 20 / 17 / 12 / 19 |
| Half score, greedy | 71 | 61 | 38 / 33 | 22 / 16 / 13 / 20 |
| Given grip family | 86 | 80 | 48 / 38 | 22 / 22 / 20 / 22 |

The primary learner missed all four first decisions at reversal and lost two net openings on restoration. Greedy was better with the richer signal. These are small development effects with correlated repeats. No streak or physical transfer claim. [CL895](../cl895_grip_play/PROTOCOL.md) asks whether the visible change in the ball's velocity can support full play.

Run `python -m scripts.continual.native_batch grip_sessions 0 1 2 3` then `python -m scripts.continual.session_effects_score` in a disposable checkout. Recorded CPU 215.94 s for successful capture and scoring, excluding compilation and setup retries.
