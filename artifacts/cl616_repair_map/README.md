# CL616 · Transfer paired corrections through learned tool geometry

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/repair_map.py) · [Verification](../../scripts/continual/repair_map_score.py) · [Evidence](results.json) · [Tests](../../tests/test_recall_credit.py)

Only nine CL565–566 teacher demonstrations passed all five height tests. For each, store how the issued joint motion changed between the original loss and the correction. Also store the change transformed through the TT1065 optical body map at the original commanded pose. The teacher used privileged data for search. The readout sees paired commands and the public cue, command reference and revised movement. No simulator state enters the readout.

At cycle four, compare relative ball position, face direction, upcoming commanded tool velocity and incoming velocity. Align three nearby corrections to the expected crossing. Reduce their weight near any of the 69 practice wins. Convert the weighted tool change back to joint changes using a damped inverse of the new local derivative. Preserve the entire prefix. Median total correction weight was .080, with 10th and 90th percentiles .005 and .435.

| Readout | CL488 legal / stable | CL523 legal / stable | Total legal |
|---|---:|---:|---:|
| Original | 98 / 85 | 42 / 40 | 140 |
| Learned geometry | 98 / 87 | 41 / 39 | 139 |
| Copy joint changes | 95 / 85 | 42 / 40 | 137 |
| Reverse geometry change | 88 / 78 | 37 / 36 | 125 |
| Permute corrections | 94 / 83 | 39 / 37 | 133 |

All 188 decisions changed. On CL488 four saves came at the cost of four prior wins. On CL523 one save came at the cost of two openings, 6596 and 13379. Three additional contacts included one nominal rescue on 6841. Stable means legal with the original and both ±1 mm shifts. The three stable rescues were 12317, 8941 and 7758. Retire this transfer rule. These are matched opportunities in earlier trajectories. No deployment or online gain follows.

Use CL510 settings. Run `python -m scripts.continual.native_batch repair_map 0 1 2 3`, then `python -m scripts.continual.repair_map_score`. The five-way verification and baseline reconstruction took 1.71 ms median and 14.82 ms p99 per case, excluding simulation. Primary implemented and verified the study. Recorded CPU time 146.36 s.
