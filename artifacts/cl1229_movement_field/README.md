# CL1229 · Learning the second and third hits from bounce practice

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/movement_field.cjs) · [Simulation](../../scripts/continual/movement_field.py) · [Replay](../../scripts/continual/movement_field_score.py) · [Tests](../../tests/test_movement_field.py) · [Results](results.json)

**Consecutive powered second and third hits increased from 8 to 15 in 32 simulated drops. The learner then lost every fourth powered hit.** Development result only. Keep the standard player.

The [training examples](../cl1228_motion_lessons/README.md) come from different rooms with bounce practice and a privileged training teacher. At each authorized exchange, find similar observations for the current forecast contact. Compute a Gaussian weighted average of their next changes in three pitch joints. Recalculate from the next camera forecast, encoder gap and previous command. No playback, future movement, seed or physics label. The other joints and later approaches use the previous controller. The learned mapping stays fixed during play. The optical history and joint response estimates update online. Every predicted change and actual receipt was checked independently, including history resets between installations.

| Player on [CL1227](../cl1227_middle_play/README.md) | Powered seconds | .66 pairs / 16 | .76 pairs / 16 | All powered hits | Pairs on first drops / 4 | Through fourth |
|---|---:|---:|---:|---:|---:|---:|
| Earlier player | 29 | 0 | 8 | 40 | 1 | 2 |
| Recent optical history | 30 | 5 | 10 | 45 | 3 | 0 |
| Average optical history | 30 | 4 | 10 | 44 | 3 | 0 |
| No past optical estimate | 30 | 4 | 9 | 43 | 3 | 0 |
| Recent, equal training weights | 29 | 4 | 8 | 41 | 2 | 0 |

**What carried across drops?** Most of the gain came from the learned movement itself. The most recent optical estimate added two pairs over using only current optical evidence, with no prior pairs lost. One gain came on the second offer in room four and one on the return to the first response in room one. Just one gain over averaging. Equal training weights lost three pairs compared with weighting outcomes. Across both unannounced changes the recent player got two pairs in eight, then three and five in the next two groups of eight. Four pairs in twelve on restoration compared with one for the earlier player. These small counts do not establish general adaptation.

**Motion and losses.** Compared with the earlier player, net powered gains by room were +1, +1, 0 and +3. Matched rapid turns fell from 2.44 to 2.38 per second and jerk divided by speed from 690 to 591 per second squared. No hold activations or sustained preparation flags. One missed activation each. Median run stayed one and best went from four to two. Pair 122721 and triples 122710 and 122722 were lost. Edge endings grew from 11 to 23. Of the 15 pairs, seven missed the next contact entirely. At the other eight fourth contacts the fastest upward speed was about 10 mm/s, below the 50 mm/s threshold. On 122710 the new movement reached 10 vs 93 mm/s. On 122722 the ball left the paddle area. The next test should distinguish running out of joint range from losing control of direction. Do not optimize the early count alone.

Run `python -m scripts.continual.native_batch movement_field 0 1 2 3` then `python -m scripts.continual.movement_field_score`. Python CPU 699.03 s generation and 188.59 s verification, excluding Node.
