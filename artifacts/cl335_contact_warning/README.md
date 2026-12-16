# CL335 · The original forecast and the changing arm state warned of all seven misses

[Protocol](PROTOCOL.md) · [Reissue](../../scripts/continual/contact_warning.py) · [Results](results.json)

Use CL312 online and CL314 hold on the ordinary arm. On the requested impact clock, estimate the ball's displacement across the blade. The original camera forecast is projected to that clock. The learned optical body map supplies face direction, position and movement. Restrict the endpoint by actual angle limits, remaining commanded travel and encoder position. Use the current observed joints and reference. Approximate a local crossing time for the moving plane. A warning means the forecast point is outside a 76 mm disk. Native contacts and legal events are only labels. All decision prefixes reproduced their original joint commands.

| First cue or time left | Misses warned, group A / B | Other attempts flagged |
|---|---|---:|
| At cue | 2 / 2 | 0 |
| 12 ticks | 3 / 2 | 0 |
| 8 ticks | 4 / 3 | 0 |
| 4 ticks | 4 / 3 | 0 |

The untouched requested pose flagged only one miss. Under the travel limit, frozen optics, earlier surface adaptation and latest post-bounce camera updates gave the same classifications at all four times. Five of seven missed requests exceeded at least one joint angle limit. Forecast accuracy alone is a weak explanation. This was a diagnostic on 38 familiar arrivals. The [whole-game intervention](../cl338_outbound_recovery/README.md) exposed limits under changed preparation. CPU .37 seconds after imports. Run `python -m scripts.continual.contact_warning` with CL161 settings.
