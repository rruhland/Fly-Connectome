# CL1262 · Better angle prediction failed to extend typical runs

[Protocol](PROTOCOL.md) · [Online controller](../../scripts/continual/follow_edge.cjs) · [Verification](../../scripts/continual/follow_edge_score.py) · [Results](results.json)

Use the [CL1261](../cl1261_pose_forecast/README.md) forecast for the proposed command in [CL1260](../cl1260_edge_play/README.md) steering. The achieved angle includes the intervention and subsequent player actions. Online recursive updates start with prior weights or zero. The frozen comparison locks just this fit. All retain normal joint and optical learning. Independent dense replay checks every prediction, receipt and first divergence.

| Method | Second | Pair | Through fourth | Hits | Median / best | Edge / after pair | Pairs by phase |
|---|---:|---:|---:|---:|---:|---:|---:|
| Balanced reference | 26 | 17 | 4 | 49 | 2 / 4 | 20 / 6 | 2 / 2 / 6 / 7 |
| Track | 26 | 16 | 4 | 48 | 1.5 / 5 | 18 / 4 | 2 / 2 / 5 / 7 |
| Transfer updating | 26 | 15 | 4 | 50 | 1 / 5 | 18 / 4 | 2 / 2 / 4 / 7 |
| Transfer frozen | 25 | 14 | 4 | 47 | 1 / 5 | 20 / 5 | 2 / 2 / 4 / 6 |
| Cold updating | 26 | 16 | 5 | 52 | 1.5 / 5 | 17 / 4 | 2 / 2 / 5 / 7 |

Phase counts are first, second, switched ball and restored ball with 4, 4, 12 and 12 offers. All missed one start, had no starts on four holds, no sustained warnings and no runs of eight. Updating transfer gained a second on 125331 and pair on 125325 over frozen. Outside the most favorable room this leaves one extra hit and zero extra pairs. Matched rapid turns 2.83/s for both and jerk per speed 689 vs 692/s².

Cold lost pairs 125324 and 125332 vs balanced. Its three extra hits disappeared outside the best room. Matched rapid turns 3.09 vs 3.29/s and jerk per speed 685 vs 673/s². Updating transfer lost another pair on 125305 and through-fourth on 125306. No promotion. A forecast of the ordinary command sequence cannot identify the effect of changing that sequence. Investigate the effect achievable at the preceding contact before adding further steering.

Run `python -m scripts.continual.native_batch follow_edge 0 1 2 3` and `python -m scripts.continual.follow_edge_score`. Python CPU 531.65 s generation and 136.20 s verification excluding Node.
