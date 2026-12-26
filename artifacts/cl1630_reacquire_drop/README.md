# CL1630 · A second chance after lowering

[Protocol](PROTOCOL.md) · [Reacquisition](../../scripts/continual/reacquire_drop.py) · [Scoring](../../scripts/continual/reacquire_drop_score.py) · [Results](results.json) · [Tests](../../tests/test_reacquire_drop.py)

**A fresh pause recovered 10 of 16 lowered releases before the nominal plane, without a premature signal or a wrong cue on the 16 matched held controls.** Four more were late, two were missed. The median timely detection left only 21.0 ms. Two had a full 30 Hz interval to spare and none had 50 ms. Continue investigating recovery in simulation. A signal this late may not help the arm.

Replay all lowerings from [CL1624](../cl1624_swept_support/README.md) and [CL1626](../cl1626_pause_match/README.md) with identical previous observation histories. The ball descends 36 mm, pauses, then leaves the hand at 480 ms. Pair each with either a pickup or a carry. These controls are a subset of the earlier negatives. This is an offline observer with no movement permission.

| Observer, 32 opportunities | Timely | Late | False | Silent |
|---|---:|---:|---:|---:|
| First Ready report | 0 | 0 | 32 | 0 |
| CL1625, first check only | 0 | 0 | 0 | 32 |
| Reset after rejection | 10 | 4 | 0 | 18 |
| Keep registration only | 10 | 4 | 0 | 18 |
| Independent CL900 | 4 | 8 | 0 | 20 |
| Either recovery with CL900 | 4 | 7 | 0 | 21 |

The [CL1625](../cl1625_release_window/README.md) observer rejected 30 first signals and timed out on two. Start over on the next exchange once. Clear wrist evidence, ball and hand tracking, timings and the drop candidate. Keeping camera landmarks and blade registration reacquired the lock at 367–400 ms instead of 433–500 ms. The final decision times were identical. Neither approach reused a past cue as evidence of the next release.

Require two signals to be within 80 ms with no new CL900 stationary lock between them for the last comparison. This is descriptive. It also corrects overcounting in the original [CL1626](../cl1626_pause_match/README.md) and [CL1627](../cl1627_release_memory/README.md) intersections. See [CL1631](../cl1631_pause_timing/README.md) for the timing audit.

Run `python -m scripts.continual.reacquire_drop G` for G from 0 through 7 in the CL1616 environment and then `python -m scripts.continual.reacquire_drop_score` with outputs absent. Recorded CPU 127.25 s.
