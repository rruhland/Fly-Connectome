# Carried direct control during an assisted wider course

The arm used one recurrent direct-joint controller across 24 new wider practice games. Six groups of four each updated its decoder using rewarded incoming movements that received a powered reply. The training log contains 36 assisted legal returns and 31 pupil legal returns (29 powered-answered). The six updates added 1,812 signed joint-action labels while retaining the previous decoder's training statistics. A teacher could take the controls during practice. Each assessment uses a frozen controller with the teacher removed.

| Paired full points | Before, legal / delivered | After, legal / delivered | Median before → after | Games reaching five before → after |
|---|---:|---:|---:|---:|
| First 24 wider points | 33/52 | 43/61 | 1 → 1 | 0 → 3 |
| Next 40 fresh wider points | 45/82 | 35/73 | 0 → 0 | 3 → 0 |
| 24 previously published harder mixed points | 8/31 | 7/30 | 0 → 0 | 0 → 0 |

Across the 64 new wider points, the arm made exactly 78 legal returns before and after practice. The gains on the first panel did not carry into the second. Twenty-two of the 40 fresh confirmation games ended at zero in each condition. In that panel four games grew, six shrank and 30 tied. The mean paired change was −0.25 returns per game (release bootstrap 95% interval −0.675 to +0.1). Keep the incoming controller as the reference. [Rally-length distributions](rally-length.png) · [First assessment and motor-memory chain](results.json) · [Independent confirmation and measured lateral coverage](confirmation/results.json) · [Harder opponent](confirmation/mixed/results.json)

There is a reproducible individual learned improvement. On release 4434 both arms touched the exact same incoming ball within 1 mm of each other. The carried controller increased forward/upward departure from 3.19/1.70 to 3.89/2.09 m/s, earning a legal return and a powered response. Reissuing each actual command tape in a separate simulation reproduced the full point, referee and placements. On the first 24 games, the median of the per-game 95th-percentile decision CPU times after camera processing was about 1.04 ms after practice. The 24 practice simulations took about 170 process CPU seconds, excluding model fitting and setup. [Opening replay](opening-4434.json)
