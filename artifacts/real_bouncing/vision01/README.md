# Vision 01 · A local flight estimate from positions alone

Run `python -m scripts.continual.bounce_view_score` from the repo root.
The two columns of errors compare the fitted flight with constant velocity
on exactly the same next measurements. Units are pixels. The contacts column
counts events per camera with any countdown in the previous 100 ms, including
the first flight in the denominator. Countdown errors are conditional on
those windows. The two cameras are projections of the same trajectory.

| Public history | Between contacts | Crossing contact | Contacts | Countdown MAE |
| --- | --- | --- | --- | --- |
| CL692 | 2.57 / 8.00 | 81.75 / 58.00 | 56/68 | 3.59 ms |
| CL692 skip every 7th | 2.47 / 10.51 | 94.72 / 66.19 | 56/68 | 3.60 ms |
| CL694 | 1.80 / 7.08 | 80.86 / 56.36 | 70/80 | 2.69 ms |
| CL694 skip every 7th | 1.95 / 9.53 | 99.22 / 71.00 | 68/80 | 2.77 ms |

Both criteria in [the protocol](PROTOCOL.md) passed. Crossing impact was
worse throughout. The model continues down even after contact. It recognized
62 reversals over 80 CL694 event views, with 672 predictions on 770 samples.
Countdown coverage alone says nothing about false alarms far from impact.
The delay correction assumes a known simulated capture clock. These are
noisy projections of public fused positions. Real image segmentation,
moving viewpoints, frame delay, changing paddle height, action consequences
and bounce success require separate tests.
