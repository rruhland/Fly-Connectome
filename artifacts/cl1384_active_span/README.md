# CL1384 · When did the arm earn the next bounce?

[Protocol](PROTOCOL.md) · [Interventions](../../scripts/continual/active_span.py) · [Results](results.json)

On two development histories of 32 releases each, keep the first k active five-joint commands and then stop changing references. Preserve inertia in the response model, settling, flex, rotation and contact physics. Keep the one missed start per history at zero. All full trajectories match and earlier impacts keep their times, speeds, radii and heights at impact. These retrospective branches cannot establish how a different controller would recover on the next drop.

| Commands kept | CL1368 short hits | Short median second rise | CL1377 neutral hits | Changing material pairs | Changing median second rise |
|---|---|---|---|---|---|
| 0 | 0 | 17.6 mm | 0 | 0 | 37.4 mm |
| 4 | 0 | 28.8 mm | 7 | 0 | 51.7 mm |
| 6 | 13 | 40.3 mm | 20 | 0 | 68.4 mm |
| 8 | 19 | 47.6 mm | 28 | 0 | 79.7 mm |
| 12 | 19 | 47.6 mm | 31 | 3 | 79.7 mm |
| 14 | 19 | 47.6 mm | 38 | 10 | 79.7 mm |
| 16 | 19 | 47.6 mm | 40 | 12 | 79.7 mm |
| Before first optical timing revision | 14 | 42.9 mm | 24 | 0 | 68.9 mm |
| Full | 19 | 47.6 mm | 40 | 12 | 79.7 mm |

Consecutive powered hits from second contact require upward speed above .05 m/s and rise of at least 45 mm. Rise medians cover 31 activated histories with absent contacts at zero. Full movement increased the second rise on 30 and 31 starts vs no movement, with median paired gains of 29.9 and 40.1 mm. Both groups lost some third contacts compared to holding still (27 to 23 and 29 to 26). There were no short pairs. Continuing on the short panel did increase median third rise from 8.7 mm after eight commands to 12.8 mm at full length.

At 18 retained commands 137733 earned an extra third powered hit at .05046 m/s and 45.23 mm. One fewer or one more lost that gain. Treat as a fragile diagnostic. No fixed stop recommendation. The practical question is whether the learner can tell, from early feedback, when further motion has value and when it can start a smoother recovery. Preserve full late opportunities on stronger rebounds.

Run `python -m scripts.continual.active_span`. CPU .46 seconds excluding external processes.
