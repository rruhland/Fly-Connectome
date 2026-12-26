# CL1157 · Separate drop history from the room to aim the paddle

[Protocol](PROTOCOL.md) · [Ready](../../scripts/continual/pose_budget.cjs) · [Simulation](../../scripts/continual/pose_budget.py) · [Audit](../../scripts/continual/pose_budget_score.py) · [Results](results.json)

Repeat [CL1155](../cl1155_pose_room/README.md) on the same four flexible simulated setups with unannounced ball, camera and grip changes. Allow a preparation target within 45 counts of the previous command, the original maximum of 34 + 11. Every original pose therefore remains available. The original limits of two counts per preparation exchange, eight during play and 34 from center remain in force. Verified all 30-exchange recoveries and replayed the controller. With and without drop memory the first trials at each range had identical prefixes, detection histories and traces.

| 32 drops | Range | Remember drops | Powered second | Pairs | Through fourth | Powered hits | Best | Preparation flags / 36 | Open at 2 s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| [Blade](../cl1148_roll_grip/README.md) | 11 | No | 24 | 7 | 0 | 31 | 2 | 7 | 1 |
| Narrow | 11 | Yes | 24 | 7 | 1 | 33 | 4 | 8 | 2 |
| Wide | 18 | No | 27 | 6 | 2 | 37 | 4 | 9 | 4 |
| Both | 18 | Yes | 28 | 6 | 3 | 40 | 4 | 8 | 3 |

All started 29, lifted the first ball on every setup, stayed inactive on four additional held trials and had median one. The first contact is passive. A powered lift requires over 50 mm/s of upward paddle speed and a rise of at least 45 mm. Mean absolute lateral speed after the passive opening fell from 98 to 96, 78 and 62 mm/s in row order. The two wider preparations exceeded 11 counts on 22 and 21 drops respectively.

**What the memory contributed.** At the original range its only gain was two hits on 114825. At the wider range it added three hits, one after dropping the strongest setup. It lost the longer run on 114805. Across the eight grip transitions, both together reached seven powered seconds vs six for wide alone, but eight hits vs ten. The nine-hit improvement over blade includes six from changing the range alone. The combined gain by installation was +3, +1, +4, +1. These are repeated development cases.

**Why keep testing.** The combination retained all original powered seconds, gained the pair on 114804 but lost 114805 and 114807. Matched rapid turns fell from 2.09 to 1.77/s and jerk per speed from 678 to 657. New preparation flags appeared on 114804, 114820 and 114832 while 114821 and 114822 cleared. Peak 100 ms travel rose from 4.70 to 4.93 mm. Every variant failed at least one criterion. Preserve the original control. Check memory on fresh installations and measure movement before release separately from movement in play. No physical readiness or table retention test.

Run `python -m scripts.continual.native_batch pose_budget 0 1 2 3` then `python -m scripts.continual.pose_budget_score`. Generation 541.21 and verification 140.10 Python CPU seconds.
