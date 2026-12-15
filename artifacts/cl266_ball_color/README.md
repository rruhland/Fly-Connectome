# CL266 · White-ball detection on matched wrist frames

[Protocol](PROTOCOL.md) · [Tracking gaps](VISIBILITY.md) · [Detector](../../scripts/continual/ball_color.py) · [Replay](../../scripts/continual/color_replay.py) · [Scoring](../../scripts/continual/color_score.py) · [Results by path](results.json)

The old detector produced **zero** sightings of the simulated white ball. The automatic detector tries the existing orange detector first, then looks for a bright, compact component with nearly equal RGB channels. This is a designed perception change. It uses a single public wrist RGB frame per decision. We froze it after development on CL197 index 0. The arena resets its palette on every render. Override that reset for the white frame only, assert the resulting color, check the ordinary RGB stream hash and recover the exact native action and event record on every path.

| CL197 paths | Panel | White matches / reference | Bit-identical sightings | Extra sightings | Automatic orange matches |
|---|---|---:|---:|---:|---:|
| Eleven shots of table experience | A | 469 / 469 | 467 | 0 | 469 |
| Eleven shots of table experience | B | 459 / 459 | 456 | 0 | 459 |
| No correction | A | 166 / 185 | 165 | 0 | 185 |
| No correction | B | 127 / 150 | 126 | 0 | 150 |

Both colors met the primary gate. The first match occurred on the first reference sighting on every path. The reference comes from the ordinary orange image. Its own accuracy is unknown. The ordinary detector and automatic orange outputs were identical on every frame.

The separate paths without correction show a limitation. All 42 white discrepancies were missing estimates. The worst path matched 18 of 31 sightings. On replay of index 5 at ticks 20, 26 and 32 the white ball merged into the same near-neutral pixel component as the gray wall. The combined component touched the right edge and contained over 14,000 pixels. All three examples were rejected. No threshold changes after scoring. The eight uncorrected paths included four interior and 31 terminal missing reference frames after first visibility. These do not count toward the 42. A gap test and matched orange comparisons are necessary before inferring behavioral effects.

Worker CPU totaled 66.83 s. On the 960 primary frames the automatic detector took about 2.25 ms per white frame and .27 ms per orange frame on average. These costs exclude rendering and control. For reproduction under CL161 settings run `python -m scripts.continual.color_replay INDEX` for 1, 2, 5, 6, 8, 11, 12 and 15, followed by `python -m scripts.continual.color_score`. No hardware was operated.
