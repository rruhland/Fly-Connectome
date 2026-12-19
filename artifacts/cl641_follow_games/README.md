# CL641 · Carry beat reset but failed to beat the frozen arm map

[Protocol](PROTOCOL.md) · [Live player](../../scripts/continual/follow_games.py) · [Audit](../../scripts/continual/follow_games_score.py) · [Tests](../../tests/test_follow_motion.py) · [Results](results.json)

Take [CL640](../cl640_follow_motion/README.md) into the first eight [CL624](../cl624_fresh_groups/README.md) development starts. Use the learned effects and direct arm feedback throughout each incoming movement. Every new arm observation updates the regression for all earlier commands within the movement, from successes and mistakes alike. Retain sufficient statistics across starts, clear at the start of each streak, or disable writes. Cold starts with an unpracticed joint regression and keeps the learned table effect bank. None of the four uses a second optical forecast. Existing public forecasting, direction choice and ready recovery remain assisted. The arm learns to reproduce its own movements without updating action preferences from the outcome.

| Body memory | Complete streaks in order | Total | Median | Zeros |
|---|---|---:|---:|---:|
| Carry | 2, 2, 4, 1, 1, 2, 6, 2 | 20 | 2 | 0 |
| Reset | 2, 3, 1, 1, 1, 2, 2, 1 | 13 | 1.5 | 0 |
| Frozen | 2, 1, 3, 4, 3, 3, 4, 1 | 21 | 3 | 0 |
| Cold | 3, 2, 1, 2, 0, 5, 2, 2 | 17 | 2 | 1 |
| Earlier rolling with optical revision | 4, 1, 11, 3, 0, 1, 2, 3 | 25 | 2.5 | 1 |

Carry and reset agreed through game one. Memory changed actions on all seven later starts. Carry gained two then five returns per half over reset and retained three after removing the biggest gain. Against frozen it lost one then tied. Against cold, removing the best gain changes +3 to −1. The 95,475 scalar labels by the end of carry include correlated horizons and joints. Neither continual advantage nor benefit from pretraining the body is established. **Close this rule.** Frozen median three is exploratory. Eight reused games cannot revise the standard reference.

All 32 new complete games passed public replay and independent native simulation with event and placement matching. Across the new games the opponent replied to 70 of 71 legal returns. Carry had one opponent miss and preserved its count. Of its 19 replies, 15 changed multiple dimensions, seven repeatedly. All used selected index zero. Coverage and 99% reliability remain open. The arm policy with memory had 1.40 ms p99 over 3,180 cycles, one 283.48 ms outlier and 273 full-loop overruns beyond 16.67 ms under simultaneous jobs. No hardware timing guarantee.

Use `python -m scripts.continual.native_batch follow_games 0 1 2 3`, repeat with slots 4 through 7 for replay, then `python -m scripts.continual.follow_games_score`. Primary implementation and verification. Recorded live, replay and audit CPU time 323.35 s.
