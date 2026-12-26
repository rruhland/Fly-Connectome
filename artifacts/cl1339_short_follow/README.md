# CL1339 · Shorter drops with the two-contact motor

[Protocol](PROTOCOL.md) · [Sessions](../../scripts/continual/short_follow.py) · [Player](../../scripts/continual/short_follow.cjs) · [Audit](../../scripts/continual/short_follow_score.py) · [Results](results.json)

**The new motor kept all 12 powered returns from CL1296 and added six singles and one follow-up.** Reuse the [CL1330 rooms](../cl1330_energy_play/README.md) with short drops, .54 and .61 surfaces, grip changes, spin, flex and public camera feedback. Apply the [CL1336](../cl1336_changing_arm/README.md) initial-response version without refitting. This holds only the body input to the pitch readout and starts the rebound input at .55 until a camera revision. Flight lessons and the underlying joint adaptation remain active.

| 32 offers | CL1296 | CL1330 initial | New |
|---|---:|---:|---:|
| Powered second contacts | 12 | 18 | 18 |
| Consecutive pairs | 0 | 0 | 1 |
| Total powered hits | 12 | 18 | 19 |
| Hits on .54 / 16 | 0 | 4 | 2 |
| Hits on first drops / 4 | 2 | 3 | 2 |
| Missed activations | 0 | 1 | 0 |
| Edge exits | 9 | 15 | 14 |
| Median run | 0 | 1 | 1 |
| Desk 65 visual matches / 8 | 4 | 6 | 6 |

Power requires upward paddle speed over 50 mm/s and rise ≥45 mm after the initial drop. Only 133031 on .61 produced a pair. All four new held controls stayed inactive. No sustained warnings. On 22.73 matched seconds vs CL1296, rapid reversals fell from 2.42 to 1.23/s and median jerk per speed from 702 to 514/s². Speed rose from 15.05 to 18.75. On 21.9 matched seconds vs CL1330 initial, rapid reversals fell from 2.47 to 1.10/s and jerk per speed from 575 to 526/s².

The weaker surface and first attempts remain concerns. Similarity in apparent interval, rise and shift to eight public recorded flights offers a check on simulation coverage only. There is no physical test here.

Run `python -m scripts.continual.native_batch short_follow 0 1 2 3`, then `python -m scripts.continual.short_follow_score` (remove the cached initial audit to repeat it). Generation 150.90 CPU s, verification 59.39 s excluding external processes.
