# CL1625 · Let the ball clear the hand

[Protocol](PROTOCOL.md) · [Observer and scoring](../../scripts/continual/release_window.py) · [Results](results.json) · [Tests](../../tests/test_release_window.py)

**Waiting briefly for evidence kept 14 of 16 ordinary and withdrawing releases and reduced 52 false or early Ready signals to one.** All eight later releases after lowering were missed. Hidden support still fooled the observer in room 162407. Reject for operation. These are post hoc variations on the same 72 simulated histories as [CL1624](../cl1624_swept_support/README.md).

| Method | Timely | Late | Wrong | Median lead, ms |
|---|---:|---:|---:|---:|
| First Ready cue | 16 | 0 | 52 | 69.4 |
| CL1624 learned at first cue | 9 | 0 | 9 | 57.7 |
| Motion alone | 16 | 0 | 28 | 29.2 |
| Fixed color | 10 | 1 | 2 | 38.0 |
| Full check on first cue frame only | 2 | 0 | 1 | 74.5 |
| Without fall envelope | 14 | 0 | 5 | 34.1 |
| Without acceleration | 14 | 0 | 1 | 34.1 |
| Full window | 14 | 0 | 1 | 34.1 |
| Independent CL900 | 6 | 6 | 0 | 27.7 |

Wait at most 80 ms of side image timestamps after the first cue. At downward displacement of 1.25 radii or more, require both sides readable, support remaining above on at least one side and no evidence of the grip moving downward with the ball. Require at least .28 m/s downward and 3 m/s² acceleration over three recent marks, using approximate scale from the held ball. An unsupported rate waits. An eligible fall-envelope violation or evidence of attached support ends the attempt. The [CL816 envelope](../cl816_release_identity/README.md) ruled out four near substitutions.

Count lead at the consuming read relative to nominal crossing of the initial paddle plane. Four detections were immediate, eight cost one 30 Hz interval and two cost two. Eight had a full interval left and four had 50 ms left. Room 162402 lost both routine starts. No active motion or changed permission. [CL1626](../cl1626_pause_match/README.md) changes the scenes and [CL1630](../cl1630_reacquire_drop/README.md) tests recovering after a premature signal.

Run `python -m scripts.continual.release_window` with the CL1624 room files and absent output. Recorded CPU 0.52 s.
