# CL1057 · Which experience helps a table shot?

[Protocol](PROTOCOL.md) · [Native branches](../../scripts/continual/body_crossover.py) · [Scoring](../../scripts/continual/body_crossover_score.py) · [Evidence](results.json) · [Tests](../../tests/test_body_crossover.py)

**The arm match mattered in both skills.** Matching bounce experience gained ten legal returns over estimating the drive from the current shot alone. Switching the donor to a different drive with identical commands cost 14 returns. With a table donor that switch cost 18. A same-body table donor gave the best total, despite worse early estimates than the same-body bounce donor.

| Prior movement and memory | Opening / 24 | Later / 81 | Legal / 105 | Mean absolute gain error at write four |
|---|---:|---:|---:|---:|
| Bounce, same drive | 22 | 60 | 82 | .048 |
| Table, same drive | 24 | 63 | 87 | .125 |
| Bounce, opposite drive | 22 | 46 | 68 | .517 |
| Table, opposite drive | 22 | 47 | 69 | .507 |
| Current shot only | 22 | 50 | 72 | .265 |
| Frozen bounce, same drive | 23 | 57 | 80 | .046 |
| Uncompensated | 23 | 48 | 71 | .280 |

Same-body bounce saved 13 shots and lost three vs current-only. Eight extra wins remained after removing the most favorable launch. All four streams gained in total. Updating vs freezing the same prior saved four and lost two, including one displaced opening. The improvement over opposite-body table was 14 wins and one loss. All five disagreements vs same-body table favored the table donor. Some table donors provided poor information on shoulder gain. The table and bounce commands had different excitation and saturation.

## What transferred

Reissue a pitch movement from [CL1052](../cl1052_blade_sessions/README.md) and one from CL510 on the **same native simulated arm**, each under two opposing drive profiles. Preserve pitch increments in radians with an intervening hold for 30 Hz commands. The hands begin in the same table pose. Use the shorter duration across sources in each stream, 27–42 observations. Infer a likelihood of command strength from starting reference, quantized encoders and sent increments. No joint is labeled with its true strength. Only shoulder, elbow and wrist pitch receive corrections. No backpropagation.

Use [CL624](../cl624_fresh_groups/README.md) states and recorded nominal commands. After six shared commands and the corresponding reference, apply hidden independent pitch gains. Reissue all subsequent commands and gain estimates from public histories. Independent native tape replay checked legal outcomes, approaches, departures and landings. The evaluator supplies the matching or opposite history. These are matched opportunities from 24 reused launches. They do not form new streaks. The synthetic drive, table readouts and known initial references remain. This is transfer of a response acquired from replayed motion, without playing a live bounce game on the table rig.

For automated selection, see [CL1059](../cl1059_body_games/README.md). For the independent desk contrast see [CL1058](../cl1058_desk_crossover/README.md). Run `python -m scripts.continual.native_batch body_crossover 0 1 2 3` then `python -m scripts.continual.body_crossover_score`. Recorded Python work 72.31 CPU seconds.
