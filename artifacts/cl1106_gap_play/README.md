# CL1106 · The more accurate deadline helped one opening and increased jerk

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/gap_play.cjs) · [Camera](../../scripts/continual/gap_play.py) · [Replay](../../scripts/continual/gap_play_score.py) · [Results](results.json) · [Tests](../../tests/test_gap_play.py)

Test [CL1105](../cl1105_stamp_clock/README.md) on the 32 CL1096 releases and four held offers. Once a confirmed optical low and two following marks are available, use the curvature from table experience to forecast the return to the first gap. Convert to motor time using the estimated startup delay or the informed 50 ms constant. Change only the current pitch readout deadline while both requests are in the future. Retain the original observer, optical updates, direct movement, limits and permission checks.

| Result | Original | Startup delay | 50 ms |
|---|---:|---:|---:|
| Active second contacts | 23 | 24 | 22 |
| First offers | 2 | 3 | 2 |
| Later offers | 21 | 21 | 20 |
| Consecutive active pairs | 0 | 0 | 0 |
| Edge exits after two touches | 11 | 11 | 11 |
| Median paddle speed at second, mm/s | 212 | 174 | 164 |
| Blade recovery flags | 3 | 4 | 3 |

Both timing variants changed the pitch deadline on 95 writes and changed issued commands on all 26 activated drops. Six missed starts each, no held activation. The startup estimate preserved every later strike against original. On their matched later windows rapid measured turns fell from 2.76 to 2.65/s but measured jerk rose from 669 to 749, a 12% increase. One extra recovery flag on 109603. Reject the direct timing replacement. A more accurate point estimate can shorten the time the arm has to develop lift.

The initial implementation consulted the forecast only on the first clock message. No deadline was changed. Discarded those runs, fixed delivery at each command and regenerated all four cases. The verifier reconstructs the optical event, checks the prediction against the read clock, replays the command and physical histories and independently solves the linear readout. The regression test requires actual command changes.

Run `python -m scripts.continual.native_batch gap_play 0 1 2 3`, then `python -m scripts.continual.gap_play_score`. Retained generation 285.78 CPU seconds plus 85.03 for checks. Discarded generation used 297.99 CPU seconds.
