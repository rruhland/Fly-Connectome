# Do successful earlier movements save practice attempts?

**No.** The prior reward ranking solved 2/14 held approaches within twelve tries. Perturbing the ordinary optical movement solved 5/14. Stop this use of the earlier movement bank.

| Starting experience and order | Held left practice (3) | Earlier fast panels (11) | Mean attempt cost |
|---|---:|---:|---:|
| Prior awards and movement diversity | 0 | 2 | 11.86 |
| Blind sample from the same bank | 1 | 2 | 10.79 |
| Initial untrained changes | 1 | 2 | 11.43 |
| Same initial changes around the ordinary stroke | 1 | 4 | 10.29 |

[TT1330](../tt1330_left_motion/summary.json) supplied 571 distinct candidate policies from seven practice launches. The new ranking uses the binary award for each candidate on each of the seven. A previous win makes other candidates for that shot less valuable. Separation between coefficient vectors favors different actions. On each held shot the arm gets one camera cue and uses joint feedback throughout each attempt. A legal return stops the retry count. The evaluator ran the full batch to preserve all controls. Unsolved cases cost 13.

These are 14 historical approaches from 13 launch IDs outside the seven training launches. Each retry resets the exact incoming ball and arm at control six. This isolates first success under convenient conditions. It does not test live recurrence, retention or complete games. All controls share the earlier basic table skill. Only the additional left movement experience differs.

[Plan](protocol.json) · [All awards](summary.json) · [Runner](../../scripts/experimental/tt1350_retry_transfer.py)
