# Does pooling demonstrations across time help early or wide flights?

**Keep the new direct movement specific to slow arrivals.** Reuse the TT766 movement on all TT754 and TT756 fixed approaches excluded from the slow trigger but early or wide at cue +6. Allow the ten-command finish to begin as early as +6 when projected time remaining reaches 6.5 controls. Keep TT754's signed vertical response. Training still uses the same 960 earlier TT476 demonstrations.

| Nominal TT670 and TT656 | Native original | Modeled original | New movement | Gains | Losses |
|---|---:|---:|---:|---:|---:|
| Wide, projected beyond 29 cm | 40/52 | 43/52 | 41/52 | 4 | 6 |
| Fast, less than 8.5 ticks left | 172/180 | 175/180 | 175/180 | 3 | 3 |
| Either | 208/225 | 212/225 | 210/225 | 7 | 9 |

The groups overlap on seven shots. The combined result includes five original modeled opening successes and four with the new field. The modeled control agreed with 213/225 native labels. The 225 interventions only have rehearsal labels and inherit the historical selection of trigger ranges. No new physical claims. No further changes to the release threshold.

[Protocol](protocol.json) · [Grades](summary.json) · [Code](../../scripts/experimental/tt770_field_transfer.py). After setup this used 22.8 CPU seconds. Run `python -m scripts.experimental.tt770_field_transfer run`.
