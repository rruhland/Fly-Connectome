# CL1083 · Remembering the first rebound improved timing but doubled rapid reversals

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/ball_law.cjs) · [Sessions](../../scripts/continual/ball_law.py) · [Replay](../../scripts/continual/ball_law_score.py) · [Results](results.json) · [Tests](../../tests/test_ball_law.py)

The [CL1082](../cl1082_short_desk/README.md) player estimates a rebound ratio when the first flight becomes visible, then starts each offer with .8 again. Pass the mean of these estimates from preceding offers into the opening prediction. Compare the latest estimate, the unchanged player and a constant .57 chosen using the challenge range. Update the stored value once per visible lesson, including unsuccessful play. Missing observations add nothing. All methods still learn flight, wrist and body corrections. The first offers exactly matched CL1082 for mean and latest.

| Opening | Later timing MAE, ms | Repeat / switch MAE | Later active seconds / 28 | Later pairs | Later hits |
|---|---:|---:|---:|---:|---:|
| Running mean | 36.6 | 29.0 / 46.5 | 8 | 1 | 10 |
| Latest lesson | 34.4 | 26.2 / 45.0 | 8 | 1 | 10 |
| Informed constant | 28.2 | 26.9 / 29.9 | 9 | 1 | 10 |
| Original | 60.0 | 66.2 / 51.9 | 7 | 2 | 9 |

Timing errors compare each player's opening estimate to its own second contact on 23 later offers. The median longest run was zero in all four. The learned estimates gained a run through fourth and lost 108015 on contact three. No version earned a strike on the 16 lowest offers. All had six misses, two preparation flags and no early writes or held activations. Two seconds can censor longer runs.

**Reject promotion.** Matched later rapid turns rose from 1.67 to 3.73 per second with mean recall despite slightly lower measured jerk per speed (814 to 803 per second squared). Total measured turns rose from 10.94 to 12.62 per second. The short-flight test deliberately shifts the response distribution. Its informed constant is a diagnostic. Timing and movement gains are distinct from successful play or evidence of general learning. [CL1084](../cl1084_short_energy/README.md) investigates how much speed was needed for the short flights.

Run `python -m scripts.continual.native_batch ball_law 0 1 2 3` then `python -m scripts.continual.ball_law_score` in a scratch checkout. Python CPU 389.03 s generation and 111.98 s replay excluding Node.
