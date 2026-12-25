# CL1111 · Advance knowledge of the required starting posture rescued 24 difficult shots reliably

[Protocol](PROTOCOL.md) · [Fit recovery](../../scripts/continual/free_stance.py) · [Native trials](../../scripts/continual/stance_trials.py) · [Results](results.json) · [Tests](../../tests/test_free_stance.py)

**Many failed shots have a playable stroke if preparation begins early enough.** Recover the exact best free-pose fit in [CL925](../cl925_early_reach/README.md) on every CL919 warning. Match its reported estimates, time, distance, error and travel deficit. Preserve the original incoming ball, opponent, guard and optical cue. Replay the original direct stroke and test the same proposed impact posture, time and speed from three different starts. Stable means legal at nominal and ±1 mm incoming height.

| Preparation | Touch | Legal of 66 | Saved / lost | Stable | Stable saves of 38 misses |
|---|---:|---:|---:|---:|---:|
| Original player's own stroke | 44 | 28 | 0 / 0 | 16 | 0 |
| Free-pose stroke from usual start | 1 | 0 | 0 / 28 | 0 | 0 |
| Advance by estimated travel deficit | 43 | 31 | 21 / 18 | 29 | 20 |
| Full fitted pre-strike pose | 58 | 50 | 27 / 5 | 44 | 24 |

The new solutions often use the other pan direction or face of the blade. Applying them from the usual pose can require more travel than the command limits permit. The deficit start moves each joint only by the excess over the estimated travel budget. The full start puts the arm at the fitted position before the terminal drive. The teacher takes at least 50 cycles for a bounded smooth transition and another 46 to settle with the ball away. Transplant only the arm and tool into the native state. Two full preparations failed the guard and two placements overlapped the environment. All four count as losses.

On 37 shots below 1.1 m the full start made 28 legal and stable returns against 11 legal and ten stable. Both head starts enabled 20 stable saves here. On 29 higher shots the full start made 22 against 17 and saved four stably. Deficit preparation only won five there. Across CL909 and CL914 separately, full preparation saved 15 and nine nominal losses stably. Of the 30 failures predicted feasible, 23 had a stable return with full preparation.

**Limit.** The teacher knew the later shot before preparing, with much more time than a player has. The matched arrivals are selected, previously examined cases. The five displaced wins matter. This does not establish a usable waiting pose or change any rally score. [CL1112](../cl1112_shared_stance/README.md) removes shot-specific preparation.

Run `python -m scripts.continual.native_batch stance_trials 0 1 2 3` then `python -m scripts.continual.stance_score`. Recorded CPU 78.75 s.
