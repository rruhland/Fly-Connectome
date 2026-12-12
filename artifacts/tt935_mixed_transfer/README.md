# Independent mixed replays

[Plan](protocol.json) · [Prior](paired.json) · [Early](early.json) · [Source](../../scripts/experimental/tt935_mixed_transfer.py)

Replay every TT934 point from the signed command records. Recompute physical arrival patches before the near contact or failure. Count actual high flights using supported native paths at or above 1.25 m. These counts differ from actual high contacts and requested high sectors.

| Measure | Prior | Early |
|---|---:|---:|
| Legal returns | 62 | 71 |
| Powered replies | 62 | 70 |
| High requests | 14 | 13 |
| Verified high flights | 8 | 9 |
| Legal on those flights | 2 | 6 |
| Actual contacts at height ≥1.25 m | 2 | 7 |
| Legal on those contacts | 1 | 5 |
| Distinct depth-resolved patches crossed on replies | 20 | 18 |
| Clearance samples | 62,574 | 68,957 |
| Minimum signed clearance | 14.84 mm | 14.84 mm |

All nine high deliveries in the early arm activated the early movement. It was used twelve times and earned nine returns in total. Opportunities changed after different arm strokes. One terminal ball struck the camera foot and counted as an arm failure. Both conditions passed the native arm clearance checks.

Run `python -m scripts.experimental.tt935_mixed_transfer early 4` and `paired 2`. The full replay cost 247 CPU seconds.
