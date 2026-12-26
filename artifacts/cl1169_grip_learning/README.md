# CL1169 · What does the arm learn after Ready?

[Protocol](PROTOCOL.md) · [Learning controls](../../scripts/continual/grip_learning.py) · [Replay](../../scripts/continual/grip_learning_score.py) · [Results](results.json) · [Tests](../../tests/test_short_margin.py)

On the same four [CL1164](../cl1164_short_margin/README.md) installations, separate two sources of improvement for [CL1167](../cl1167_mount_reserve/README.md). Anchor still recalibrates from wrist appearance and learns joint response, but never associates the grip with an observed flight. Startup continues to associate flights with grip but freezes joint learning after the initial preparation. Both retain the 26-count allowance, table-derived motor prior and optical experience from earlier simulated bouncing. The wide control uses 18 counts. Replay verified identical opening commands and detections for anchor and grip, motor writes after setup only on anchor among the new controls, and use of flight cues on 28 of 32 startup drops versus zero for anchor.

| 32 releases | Second contacts | Powered seconds | Pairs | Powered hits | Best run | Edge exits | Hits on 12 [desk matches](../cl1168_desk_neighbors/README.md) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Anchor | 21 | 9 | 0 | 9 | 1 | 31 | 4 |
| Startup | 31 | 15 | 1 | 16 | 2 | 16 | 7 |
| Wide | 24 | 12 | 2 | 14 | 2 | 20 | 7 |
| Grip | 31 | 16 | 4 | 22 | 4 | 11 | 10 |

**Learning from flight helped keep the ball on the blade.** Grip reduced mean absolute lateral speed after the opening from 199 to 77 mm/s versus anchor. Hit gains by installation were +3, +7, +2 and +1. Continuing joint learning helped mainly on later lifts. Compared with startup, grip gained one powered second and five later hits, with gains of +1, +3, 0 and +2. Half that difference came from 116417 alone, which accounts for the entire gain over startup on the fixed desk subset. Both comparisons remained positive after excluding the best installation. These are changes to whole histories and their subsequent observations. They do not establish independent additive effects.

**No promotion.** Grip retained all prior powered seconds, pairs and triples against each control. All started 32 times, scored two hits across the four first drops, kept four held trials inactive and had the same two preparation flags. Median run was 0.5 for grip, zero otherwise. Matched rapid turns per second increased from 1.08 to 1.52 vs anchor, 1.59 to 2.34 vs startup and 1.64 to 1.82 vs wide. Each comparison uses its own shared time windows. All exceeded the 10% limit. These are repeated development conditions, with no hardware or table retention test.

Run `python -m scripts.continual.native_batch grip_learning 0 1 2 3` then `python -m scripts.continual.grip_learning_score` with the archived Desk 65 object available. Generation 298.46 and replay 111.56 Python CPU seconds.
