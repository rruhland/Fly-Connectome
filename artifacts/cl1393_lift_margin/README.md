# CL1393 · What was left of the lift advantage?

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/lift_margin.py) · [Results](results.json)

The prescribed 45 mm threshold gave local updates seven extra powered hits with no losses across [CL1389](../cl1389_local_pitch/README.md) and [CL1391](../cl1391_local_rooms/README.md). A post hoc check changes the interpretation. Keep the original requirement and vary it for diagnosis only. Each cell gives local / frozen hits across 32 attempts. Count consecutive strikes after contact one while upward paddle speed exceeds .05 m/s.

| Minimum rise | 35 mm | 40 mm | 45 mm | 50 mm | 55 mm |
|---|---|---|---|---|---|
| Repeated setups | 37 / 32 | 32 / 28 | 29 / 23 | 23 / 19 | 18 / 19 |
| Fresh setups | 34 / 37 | 30 / 30 | 25 / 24 | 21 / 23 | 17 / 19 |

Assign zero rise to missing contacts and include unsuccessful drops. The mean second rise changed by +3.42 mm on the repeated setups and −1.36 on the fresh ones. Room changes were +6.79, +1.39, +5.53, −.03 and −2.45, +.39, −3.87, +.49 mm. On the weaker material the changes were +5.89 and +.37 mm. On the stronger material +.95 and −3.08 mm. The mean third rise declined on both panels, −2.15 and −1.39 mm. Across 56 later offers it fell on 35 and rose on 10. Whole histories diverge, so this cannot attribute every change to a particular movement.

Keep the local branch as a comparison. The effect on task performance was not robust enough for a default change. Next investigate whether the motor can learn to preserve enough vertical motion and usable working range for the following strike. Include contact location, missed opportunities and physical settling. Avoid selecting a policy for marginal crossings alone.

Run `python -m scripts.continual.lift_margin`. CPU .84 seconds.
