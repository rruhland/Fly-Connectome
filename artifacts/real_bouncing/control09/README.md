# Control 09 · Operating near the Sandbox ceiling

[Protocol](PROTOCOL.md) · [Nominal trials](nominal.json) · [Loaded trials](load.json)

Eight new simulated drops per row, four each with original and changed
load. The Sandbox follower validator and native motion block encoder
both support up to 100 raw. Speed stays fixed at 35°/s. In the last two
rows the command also stays at 100. Only the simulated drive converts it
to a higher acceleration. The table motor is frozen in the profile sweep.
Goal continues to use optical feedback and adjust its height cue.

| Condition | Nominal | Load | First 1.5 s | 12–20 cm | Mean absolute error from 16 cm, mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Goal 75 | 58 | 36 | 28 | 37 | 43.9 |
| Goal 90 | 45 | 47 | 25 | 53 | 38.7 |
| Goal 100 | 43 | 50 | 25 | 57 | 36.8 |
| CL694 at 100 | 36 | 37 | 24 | 38 | 46.7 |
| Goal with issued updates at 100 | 41 | 50 | 26 | 43 | 41.4 |
| Passive | 15 | 13 | 28 | 11 | 50.2 |
| Cold at 100 | 17 | 15 | 22 | 12 | 58.1 |
| Goal 100, simulated 1.5× gain | 44 | 53 | 24 | 48 | 44.3 |
| Goal 100, simulated 2× gain | 42 | 53 | 25 | 52 | 39.7 |

The 100 profile had the most target-band rises and the lowest height
error. Total counts were similar for 75, 90 and 100 (94, 92 and 93).
Relative to 75, 100 won three drops, tied one and lost four. On seed
11803 the change cost 11 rises. On 11904 it gained 11. Both hypothetical
drives lost two previous wins against 100 on the original body. Early
counts do not show an advantage over holding. On 11901 cold expired at
tick 248. Acknowledged updates gained nine on 11902 and lost nine on
11904 and two on 11802. These are small matched panels with substantial
sensitivity. They do not establish a physical optimum.

Reproduce with the [Control 07 dependencies](../control07/README.md)
and `python -m scripts.bouncing.profile_score --ceiling nominal load`.
The study uses the in-memory Sandbox bus. A separate 72-step identification
demo returned 100 on each of six acceleration registers after hold, and a
101-cycle CL694 replay verified every simulated write. No physical servo
was queried. The next measurement is a real, attended reversal with
verified targets, a post-hold register sample and timestamped encoder fits.
