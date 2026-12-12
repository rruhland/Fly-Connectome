# Changed ball and contact response

Four new releases used the wrist alone. Relative to the original native body, the ball was 12% lighter, paddle contact stiffness 18% lower, damping 14% higher and friction 15% higher. TT1295 motor, wind and optics were unchanged. Both players began with the TT1290 endpoint and no earlier bounce attempts.

**The registered alignment gate failed.** In three of four pairs, the first command difference came at tick 10, before physical separation. The online player can already update gravity from the descending images. In all pairs, the release and first contact records still matched and only paddle separation differed at the apex. Mean absolute error from 120 mm was 16.5 mm online and 23.9 mm frozen over the first 15 flights per drop. All survived seven seconds. On the first seed the nominal body control lost after two bounces. These comparisons are descriptive.

[TT1321](../tt1321_rebound_only/README.md) isolates the post-contact update with separate seeds and the original alignment requirement. The simulator contact parameters are hidden from both players.

[Plan](protocol.json) · [Results](summary.json) · [Runner](../../scripts/experimental/tt1320_soft_rebound.py)
