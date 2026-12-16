# CL302 · Steering a moving return cost 19 prior legal wins

[Protocol](PROTOCOL.md) · [Native trials](../../scripts/continual/moving_contact.py) · [Reissue](../../scripts/continual/moving_contact_score.py) · [Results](results.json)

**Stop orientation-only control on moving strikes.** The same feedback law as [CL301](../cl301_direction/README.md) helped the arm reach the requested half compared with withholding its calibration. Against the original CL242 stroke, it gained six target hits but lost 16 legal returns on balance. All 19 displaced legal returns still made contact. The 12 misses were on two launches where the corresponding original attempts were already illegal. Focus on the effect of a moving impact.

| Final movement | Contacts / 96 | Legal / 96 | Requested half / 96 | Both halves / 48 | Target counts A, B, C |
|---|---:|---:|---:|---:|---|
| Table calibration | 84 | 60 | 44 | 18 | 16, 12, 16 |
| No calibration | 84 | 49 | 25 | 8 | 9, 7, 9 |
| Sign only | 84 | 62 | 46 | 18 | 18, 13, 15 |
| Hold last reference | 88 | 0 | 0 | 0 | 0, 0, 0 |
| Original stroke | 96 | 76 | 38 | 0 | 15, 13, 10 |

The 96 requests reuse **twelve** simulated incoming balls at four mount rotations with both target signs. The original is indifferent to the target, so each legal original earns one of two possible hits. The full estimate gained 24 target hits and displaced five versus zero calibration. Against the original it gained 26 targets, displaced 20, saved three legal returns and displaced 19. The sign control was competitive despite its poorer first-drop precision. Steering both ways worked on five distinct launches, including four that worked with all four mounts.

The original CL242 player supplied the approach and a forecast from stereo history. Five controls before estimated impact, a requested exit velocity minus forecast incoming velocity defined the direction. A single shared orientation controller then issued rates from fresh joint readings. No contact preceded this handoff. Table coverage here uses a 92 mm mount and the drop setup used 98 mm. This is a restricted transfer of calibration and feedback after a prepared motion, with archived observations and frozen memory. It is insufficient for a shared autonomous policy or a qualification score.

The harness reconstructs each physical prefix to obtain the current encoder row. Only this row, accumulated references, body map, table calibration and requested direction enter the feedback controller. The test harness uses native replays for evaluation and is slower than real time. Every finite feedback reading matched final native reissue. Both native evaluations matched on approach, landing and legality. The replay audit rebuilt the earlier motion and all 3,760 feedback calls. Trials used 136.23 worker CPU seconds. In the CL161 environment run `python -m scripts.continual.moving_contact SLOT` for slots 0 through 3 in a scratch checkout, then `python -m scripts.continual.moving_contact_score`.
