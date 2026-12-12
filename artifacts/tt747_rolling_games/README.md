# Actual native games of the rolling movement policy

**369 returns and a median of 6.5 over 24 complete historical streaks.** The long tail improved. The ordinary TT708 drive retains the stronger median. Four starts failed immediately under either policy, with two openings gained and two lost. Keep the original comparator. This is the fixed TT742 controller without TT745 edits. It cannot qualify as the carried learner.

| TT595 closing assignments | Median | Total | Immediate failures | Best | Opponent answers |
|---|---:|---:|---:|---:|---:|
| TT553 | 2 | 100 | 8 | 22 | 100 |
| TT708 ordinary drive | 8 | 221 | 4 | 33 | 220 |
| TT742 rolling | 6.5 | 369 | 4 | 76 | 367 |

All first arrivals matched [TT731](../tt731_opening_course/README.md). Later trajectories can differ because the opponent physically reacts to the arm. Eleven games improved, eleven shortened and two tied versus ordinary drive. The change produced five games reaching 30. All five were assigned compact starts. Across the 12 compact assignments, median rose from 9.5 to 23 and total rose from 140 to 293. Across the 12 lateral assignments, median fell from 7.5 to 5.5 and total from 81 to 76. Assignment describes the opponent condition, distinct from each actual shot's lane. Each stratum had two immediate misses.

TT478 answered 367/369 (99.46%). Both opponent misses led to another serve with the count unchanged. Both subsequent first returns were legal. All streaks ended on arm faults. Out of 393 arrivals the observed lanes were 110 left, 179 middle and 104 right. Receive-line horizontal range was −.340 to +.313 m, height .881 to 1.100 m and speed 2.75 to 4.85 m/s. This does not establish coverage of every physically reachable shot.

From the standard visual cue the actor recomputes its compact movement on each of eleven successive optical readings. The corresponding drive and current encoder feedback issue one bounded joint command. The last reading supplies all remaining drives through control 20 with live feedback. Hold if the ball has yet to depart. The audit reconstructed 4,323 forecasts and all 9,687 commands including holds from logged public histories. Native point execution used 445 CPU seconds. [TT748](../tt748_rolling_calibration/README.md) compares training grades with the actual outcomes.

## Independent native replay

[Game 18](rolling-18.json.gz) scored **76**, all physically answered, on one compact start. [Replay](witness-18.json.gz) reissued 7,395 signed commands without the learned controller or camera and matched events and placements through an own-half arm fault at 123.2375 s. Zero penetration across 59,154 physical samples and the terminal state. The closest pair was the mounting plate and upper arm at 15.186 mm. Replay took 97.8 CPU seconds. The reused TT613 verifier names its input role “carry” internally. The source hash points to this fixed controller.

[Protocol](protocol.json) · [Results](summary.json) · [Controller](../../scripts/experimental/tt747_rolling_games.py) · [Audit](../../scripts/experimental/tt747_report.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt747_rolling_games "$i" & done
wait
python -m scripts.experimental.tt747_report report
python -m scripts.experimental.tt747_report witness
```
