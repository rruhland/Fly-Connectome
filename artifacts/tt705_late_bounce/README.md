# Do late bounces explain enough failures to warrant a separate skill?

**No.** Only three of 48 TT553 failures on two historical panels were in the optically predicted late group. Using the actual time of bounce also caught just three. All four teacher failures in TT704 came from late bounces, but that small selected sample gives a misleading picture of the overall bottleneck.

| Panel | Predicted late, faults / offers | Other, faults / offers | Actual late, faults / offers |
|---|---:|---:|---:|
| TT582 stock continuations | 4 / 5 | 18 / 123 | 5 / 9 |
| TT703 coached first shot | 1 / 1 | 12 / 126 | 2 / 2 |
| TT568 stock | 2 / 3 | 22 / 145 | 2 / 7 |
| TT571 stock | 1 / 3 | 23 / 175 | 1 / 6 |

At the public cue, extrapolate a descending ball under gravity to 0.78 m. Flag a remaining time of at least 4.5 controls. The actual comparison counts bounces at least five ticks after the cue. Timing from native events is retrospective only. TT582 and TT703 share requests and initial states. Some TT643 parent games also appear in TT582 with different future draws. These panels do not constitute independent qualification. Stop before teaching a new late-bounce controller.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt705_late_bounce.py)

```bash
python -m scripts.experimental.tt705_late_bounce design
python -m scripts.experimental.tt705_late_bounce run
```
