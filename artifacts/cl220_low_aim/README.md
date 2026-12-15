# CL220 · Sideways aim expanded low return coverage in practice

[Plan](PROTOCOL.md) · [Native teacher](../../scripts/continual/low_aim.py) · [Results](results.json) · [Audit](../../scripts/continual/low_aim_score.py)

**An offline teacher found stable returns on two of twelve previously uncovered low arrivals.** Both selectors drew from the same set of inverse wrist solutions near the lower shoulder and elbow limits. Within matched bins of contact time, radius and drive, one minimized projected depth, net, radial and effort costs. The other added lateral landing error. Both kept commands up to the first public cue. The teacher then used future ball flight and multiple attempts. This is evidence of possible movement, with no gain established in play.

| Native selections | Actions | Contact | Forward | Legal actions | Inputs with a legal shot | Inputs stable across ±1 mm |
|---|---:|---:|---:|---:|---:|---:|
| CL200 menu | 154 | 20 | 13 | 4 | 2 | 1 |
| Depth | 78 | 68 | 57 | 9 | 3 | 3 |
| Depth and lateral aim | 78 | 68 | 66 | 24 | 4 | 4 |

Both teachers stabilized 43 and preserved 80. Both opened 4 and only the aim-aware selection opened 46. Stable requires the same movement at nominal height and both offsets. Seven of fourteen inputs had no eligible selection. Cases 1 and 62 had no sampled face match, and 20, 36, 57, 115 and 132 had no projected drive after the earlier screens. Cases 68, 73 and 123 had options but zero legal results. The two teachers can pick identical actions within a bin. The input counts matter more than treating 78 options as independent trials.

## Origin of the test

An independent review of [CL215](../cl215_low_edge/README.md) suggested horizontal aim. Restrict the 1,530 contacts to 583 inside the 76 mm radius. Keep measured exit speed and elevation, redirect horizontally toward (0, .55) and project with drag and no spin. Sixteen projected legal exits covered five cases. Instead adding up to 1 m/s of paddle drive along the measured face normal, with a 1.935 impulse factor, gave five on two. This motivated a matched native test. The interior test excludes successes. Among the 20 contacts of the old eleven-action menu, four were inside and only one interior exit projected legal, while there were four actual legal returns in total.

The first validation found that the historical archive included ±1 mm outcomes even for nominal failures. The final run recomputed every control at all three heights in all four shards. All 154 matched. New candidates test offsets conditional on nominal success. 684 native executions and scoring took 58.25 CPU seconds in the final run. Reproduce with `python -m scripts.continual.low_aim` to create missing shards, then `python -m scripts.continual.low_aim_score`. See [CL221](../cl221_low_recall/README.md) for the independent-launch transfer test.
